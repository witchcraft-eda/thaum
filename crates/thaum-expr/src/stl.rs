//! Signal Temporal Logic (`STL`) AST and quantitative robustness semantics
//! over dimension-checked physical waveform traces.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::{Not, Range};

use thaum::f64::{Time, second};
use thaum::parsing::Dimension;
use thaum::{DynQuantity, Float, Magnitude};

use crate::ExprError;
use crate::ast::{DimEnv, TypedExpr};

/// Inequality comparator used in an atomic [`StlPredicate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CompareOp {
    /// Greater than or equal (`lhs >= rhs`), robustness margin `lhs - rhs`.
    Ge,
    /// Strictly greater than (`lhs > rhs`), robustness margin `lhs - rhs`.
    Gt,
    /// Less than or equal (`lhs <= rhs`), robustness margin `rhs - lhs`.
    Le,
    /// Strictly less than (`lhs < rhs`), robustness margin `rhs - lhs`.
    Lt,
}

impl CompareOp {
    /// Operator symbol string for diagnostics.
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Ge => ">=",
            Self::Gt => ">",
            Self::Le => "<=",
            Self::Lt => "<",
        }
    }
}

/// Dimension-checked atomic inequality `lhs <op> rhs`.
///
/// Quantitative robustness is measured in the coherent SI unit of `lhs` and
/// `rhs`: positive when satisfied, negative when violated.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StlPredicate {
    lhs: TypedExpr,
    op: CompareOp,
    rhs: TypedExpr,
}

impl StlPredicate {
    /// Construct a dimension-checked STL inequality predicate.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::DimensionMismatch`] if `lhs.dimension() != rhs.dimension()`.
    pub fn new(lhs: TypedExpr, op: CompareOp, rhs: TypedExpr) -> Result<Self, ExprError> {
        if lhs.dimension() != rhs.dimension() {
            return Err(ExprError::DimensionMismatch {
                op: op.symbol(),
                lhs: lhs.dimension(),
                rhs: rhs.dimension(),
            });
        }

        Ok(Self { lhs, op, rhs })
    }

    /// Borrow the left-hand side expression.
    #[must_use]
    pub const fn lhs(&self) -> &TypedExpr {
        &self.lhs
    }

    /// Return the comparison operator.
    #[must_use]
    pub const fn op(&self) -> CompareOp {
        self.op
    }

    /// Borrow the right-hand side expression.
    #[must_use]
    pub const fn rhs(&self) -> &TypedExpr {
        &self.rhs
    }

    /// Return the common physical [`Dimension`] of both sides of the predicate.
    #[must_use]
    pub const fn dimension(&self) -> Dimension {
        self.lhs.dimension()
    }

    /// Evaluate the signed SI robustness margin at a single signal snapshot.
    ///
    /// Returns `lhs_si - rhs_si` for [`CompareOp::Ge`]/[`CompareOp::Gt`] and
    /// `rhs_si - lhs_si` for [`CompareOp::Le`]/[`CompareOp::Lt`].
    ///
    /// # Errors
    ///
    /// Returns [`ExprError`] if evaluating either side fails or if the margin
    /// overflows to a non-finite value.
    pub fn robustness_at(&self, values: &BTreeMap<String, DynQuantity>) -> Result<f64, ExprError> {
        let lhs_si = self.lhs.evaluate(values)?.si();
        let rhs_si = self.rhs.evaluate(values)?.si();

        let margin = match self.op {
            CompareOp::Ge | CompareOp::Gt => lhs_si - rhs_si,
            CompareOp::Le | CompareOp::Lt => rhs_si - lhs_si,
        };

        if !margin.is_finite() {
            return Err(ExprError::NonFiniteValue);
        }

        Ok(margin)
    }
}

/// Non-negative inclusive temporal offset interval `[start, end]` for STL operators.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TimeInterval {
    /// Inclusive start offset (must be finite and `>= 0`).
    pub start: Time,
    /// Inclusive end offset (must be finite and `>= start`).
    pub end: Time,
}

impl TimeInterval {
    /// Construct a validated temporal offset interval `[start, end]`.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::InvalidTimeInterval`] if either bound is non-finite,
    /// `start < 0`, or `end < start`.
    pub fn new(start: Time, end: Time) -> Result<Self, ExprError> {
        let interval = Self { start, end };
        let _ = interval.bounds_si()?;

        Ok(interval)
    }

    fn bounds_si(self) -> Result<(f64, f64), ExprError> {
        let s = self.start.in_unit(second);
        let e = self.end.in_unit(second);

        if !s.is_finite() || !e.is_finite() || s < 0.0 || e < s {
            return Err(ExprError::InvalidTimeInterval);
        }

        Ok((s, e))
    }
}

/// Signal Temporal Logic formula tree.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StlFormula {
    /// Atomic dimensional inequality predicate.
    Atomic(StlPredicate),
    /// Logical negation (`¬φ`), with robustness `-ρ(φ)`.
    Not(Box<StlFormula>),
    /// Logical conjunction (`φ ∧ ψ`), with robustness `min(ρ(φ), ρ(ψ))`.
    And(Box<StlFormula>, Box<StlFormula>),
    /// Logical disjunction (`φ ∨ ψ`), with robustness `max(ρ(φ), ρ(ψ))`.
    Or(Box<StlFormula>, Box<StlFormula>),
    /// Logical implication (`φ → ψ`), equivalent to `¬φ ∨ ψ`.
    Implies(Box<StlFormula>, Box<StlFormula>),
    /// Globally / Always (`G_I φ`), taking the minimum over the future window `I`.
    Always {
        /// Optional bounded offset window `[start, end]`; `None` spans to the trace end.
        interval: Option<TimeInterval>,
        /// Sub-formula required to hold across the window.
        body: Box<StlFormula>,
    },
    /// Finally / Eventually (`F_I φ`), taking the maximum over the future window `I`.
    Eventually {
        /// Optional bounded offset window `[start, end]`; `None` spans to the trace end.
        interval: Option<TimeInterval>,
        /// Sub-formula required to hold at some point in the window.
        body: Box<StlFormula>,
    },
    /// Until (`φ U_I ψ`), requiring `φ` to hold continuously until `ψ` holds within `I`.
    Until {
        /// Optional bounded offset window `[start, end]`; `None` spans to the trace end.
        interval: Option<TimeInterval>,
        /// Holding condition required prior to release.
        lhs: Box<StlFormula>,
        /// Release condition required within the window.
        rhs: Box<StlFormula>,
    },
}

impl StlFormula {
    /// Wrap an atomic [`StlPredicate`] as a formula.
    #[must_use]
    pub const fn atomic(predicate: StlPredicate) -> Self {
        Self::Atomic(predicate)
    }

    /// Construct logical negation `¬phi`.
    #[must_use]
    pub fn negate(phi: Self) -> Self {
        Self::Not(Box::new(phi))
    }

    /// Construct logical conjunction `lhs ∧ rhs`.
    #[must_use]
    pub fn and(lhs: Self, rhs: Self) -> Self {
        Self::And(Box::new(lhs), Box::new(rhs))
    }

    /// Construct logical disjunction `lhs ∨ rhs`.
    #[must_use]
    pub fn or(lhs: Self, rhs: Self) -> Self {
        Self::Or(Box::new(lhs), Box::new(rhs))
    }

    /// Construct logical implication `lhs → rhs`.
    #[must_use]
    pub fn implies(lhs: Self, rhs: Self) -> Self {
        Self::Implies(Box::new(lhs), Box::new(rhs))
    }

    /// Construct `G_interval body`.
    #[must_use]
    pub fn always(interval: Option<TimeInterval>, body: Self) -> Self {
        Self::Always {
            interval,
            body: Box::new(body),
        }
    }

    /// Construct `F_interval body`.
    #[must_use]
    pub fn eventually(interval: Option<TimeInterval>, body: Self) -> Self {
        Self::Eventually {
            interval,
            body: Box::new(body),
        }
    }

    /// Construct `lhs U_interval rhs`.
    #[must_use]
    pub fn until(interval: Option<TimeInterval>, lhs: Self, rhs: Self) -> Self {
        Self::Until {
            interval,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    /// Compute the discrete-time quantitative robustness series `ρ(φ, t_i)` for every sample `i`.
    ///
    /// Samples with `t[i] + start <= t[j] <= t[i] + end` (with endpoint tolerance
    /// `1e-12 * span + 16 * f64::EPSILON * (|t[i]| + end)`) form the temporal
    /// window. If a finite-trace window contains no sample points (for example
    /// near the tail of a trace), evaluation falls back deterministically to the
    /// nearest boundary sample `j >= i`, preserving exact temporal duality
    /// `ρ(G_I φ) == -ρ(F_I ¬φ)` at every index.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::EmptyTrace`] if `trace` is empty,
    /// [`ExprError::InvalidTimeInterval`] if any temporal operator carries an
    /// invalid [`TimeInterval`], or any evaluation error raised by atomic predicates.
    pub fn robustness_series(&self, trace: &StlTrace) -> Result<Vec<f64>, ExprError> {
        if trace.is_empty() {
            return Err(ExprError::EmptyTrace);
        }

        let times_si: Vec<f64> = trace.times.iter().map(|t| t.in_unit(second)).collect();
        let span = times_si[times_si.len() - 1] - times_si[0];

        self.eval_series(trace, &times_si, span)
    }

    /// Compute the quantitative robustness `ρ(φ, t_0)` at the initial sample `t_0`.
    ///
    /// # Errors
    ///
    /// Returns any [`ExprError`] produced by [`Self::robustness_series`].
    pub fn robustness(&self, trace: &StlTrace) -> Result<f64, ExprError> {
        let series = self.robustness_series(trace)?;

        series.first().copied().ok_or(ExprError::EmptyTrace)
    }

    /// Return `true` iff the formula is strictly satisfied at `t_0` (`robustness > 0.0`).
    ///
    /// # Errors
    ///
    /// Returns any [`ExprError`] produced by [`Self::robustness`].
    pub fn is_satisfied(&self, trace: &StlTrace) -> Result<bool, ExprError> {
        Ok(self.robustness(trace)? > 0.0)
    }

    fn eval_series(
        &self,
        trace: &StlTrace,
        times_si: &[f64],
        span: f64,
    ) -> Result<Vec<f64>, ExprError> {
        let n = times_si.len();

        match self {
            Self::Atomic(pred) => {
                let mut out = Vec::with_capacity(n);
                let mut snapshot = BTreeMap::new();

                for i in 0..n {
                    for (name, samples) in &trace.signals {
                        if let Some(slot) = snapshot.get_mut(name) {
                            *slot = samples[i].clone();
                        } else {
                            snapshot.insert(name.clone(), samples[i].clone());
                        }
                    }

                    out.push(pred.robustness_at(&snapshot)?);
                }

                Ok(out)
            }
            Self::Not(inner) => {
                let series = inner.eval_series(trace, times_si, span)?;

                Ok(series.into_iter().map(|v| -v).collect())
            }
            Self::And(lhs, rhs) => {
                let a = lhs.eval_series(trace, times_si, span)?;
                let b = rhs.eval_series(trace, times_si, span)?;

                Ok(a.into_iter()
                    .zip(b)
                    .map(|(x, y)| Float::min(x, y))
                    .collect())
            }
            Self::Or(lhs, rhs) => {
                let a = lhs.eval_series(trace, times_si, span)?;
                let b = rhs.eval_series(trace, times_si, span)?;

                Ok(a.into_iter()
                    .zip(b)
                    .map(|(x, y)| Float::max(x, y))
                    .collect())
            }
            Self::Implies(lhs, rhs) => {
                let a = lhs.eval_series(trace, times_si, span)?;
                let b = rhs.eval_series(trace, times_si, span)?;

                Ok(a.into_iter()
                    .zip(b)
                    .map(|(x, y)| Float::max(-x, y))
                    .collect())
            }
            Self::Always { interval, body } => {
                let bounds = interval.map(TimeInterval::bounds_si).transpose()?;
                let body_rho = body.eval_series(trace, times_si, span)?;
                let mut out = Vec::with_capacity(n);

                for i in 0..n {
                    let window = sample_window(times_si, i, bounds, span);
                    let mut acc = body_rho[window.start];

                    for &v in &body_rho[(window.start + 1)..window.end] {
                        acc = Float::min(acc, v);
                    }

                    out.push(acc);
                }

                Ok(out)
            }
            Self::Eventually { interval, body } => {
                let bounds = interval.map(TimeInterval::bounds_si).transpose()?;
                let body_rho = body.eval_series(trace, times_si, span)?;
                let mut out = Vec::with_capacity(n);

                for i in 0..n {
                    let window = sample_window(times_si, i, bounds, span);
                    let mut acc = body_rho[window.start];

                    for &v in &body_rho[(window.start + 1)..window.end] {
                        acc = Float::max(acc, v);
                    }

                    out.push(acc);
                }

                Ok(out)
            }
            Self::Until { interval, lhs, rhs } => {
                let bounds = interval.map(TimeInterval::bounds_si).transpose()?;
                let lhs_rho = lhs.eval_series(trace, times_si, span)?;
                let rhs_rho = rhs.eval_series(trace, times_si, span)?;
                let mut out = Vec::with_capacity(n);

                for i in 0..n {
                    let window = sample_window(times_si, i, bounds, span);

                    let mut lhs_prefix_min = lhs_rho[i];
                    if window.start > i + 1 {
                        for &v in &lhs_rho[(i + 1)..window.start] {
                            lhs_prefix_min = Float::min(lhs_prefix_min, v);
                        }
                    }

                    let mut best = f64::NEG_INFINITY;
                    for j in window {
                        lhs_prefix_min = Float::min(lhs_prefix_min, lhs_rho[j]);
                        let candidate = Float::min(rhs_rho[j], lhs_prefix_min);
                        best = Float::max(best, candidate);
                    }

                    out.push(best);
                }

                Ok(out)
            }
        }
    }
}

impl Not for StlFormula {
    type Output = Self;

    fn not(self) -> Self::Output {
        Self::negate(self)
    }
}

/// Find the non-empty contiguous sample index range `j_start..j_end` (`j_start >= i`)
/// corresponding to `t[j] ∈ [t[i] + start, t[i] + end]`, falling back deterministically
/// to the nearest boundary sample when no grid point lands inside the window.
fn sample_window(
    times_si: &[f64],
    i: usize,
    bounds: Option<(f64, f64)>,
    span: f64,
) -> Range<usize> {
    let n = times_si.len();

    let Some((start, end)) = bounds else {
        return i..n;
    };

    let t_i = times_si[i];
    let lo = t_i + start;
    let hi = t_i + end;
    let tol = 1e-12 * span + 16.0 * f64::EPSILON * (Magnitude::abs(t_i) + end);

    let sub = &times_si[i..];
    let rel_start = sub.partition_point(|&t| t < lo - tol);
    let rel_end = sub.partition_point(|&t| t <= hi + tol);

    let j_start = i + rel_start;
    let j_end = i + rel_end;

    if j_start < j_end {
        return j_start..j_end;
    }

    if j_start >= n {
        return (n - 1)..n;
    }

    if j_start == i {
        return i..(i + 1);
    }

    let left = j_start - 1;
    let right = j_start;
    let dist_left = lo - times_si[left];
    let dist_right = times_si[right] - hi;

    if dist_left < dist_right {
        left..(left + 1)
    } else {
        right..(right + 1)
    }
}

/// Validated discrete-time waveform trace carrying strictly increasing timestamps
/// and uniformly sampled physical signals.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StlTrace {
    times: Vec<Time>,
    signals: BTreeMap<String, Vec<DynQuantity>>,
    env: DimEnv,
}

impl StlTrace {
    /// Construct and validate a physical waveform trace.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::EmptyTrace`] if `times` is empty or any signal vector
    /// is empty, [`ExprError::InvalidTimeInterval`] if timestamps are non-finite or
    /// not strictly increasing, [`ExprError::InvalidVariableSet`] if any signal
    /// length differs from `times.len()`, [`ExprError::NonFiniteValue`] if any
    /// sample value is non-finite, or [`ExprError::DimensionMismatch`] if a single
    /// signal changes physical [`Dimension`] across samples.
    pub fn new(
        times: Vec<Time>,
        signals: BTreeMap<String, Vec<DynQuantity>>,
    ) -> Result<Self, ExprError> {
        if times.is_empty() {
            return Err(ExprError::EmptyTrace);
        }

        let mut prev_t: Option<f64> = None;
        for &t in &times {
            let t_si = t.in_unit(second);
            if !t_si.is_finite() {
                return Err(ExprError::InvalidTimeInterval);
            }

            if let Some(prev) = prev_t
                && t_si <= prev
            {
                return Err(ExprError::InvalidTimeInterval);
            }

            prev_t = Some(t_si);
        }

        let expected_len = times.len();
        let mut env = DimEnv::new();

        for (name, samples) in &signals {
            if samples.is_empty() {
                return Err(ExprError::EmptyTrace);
            }

            if samples.len() != expected_len {
                return Err(ExprError::InvalidVariableSet(
                    "signal length does not match time axis",
                ));
            }

            let dim0 = samples[0].dimension();

            for sample in samples {
                if !sample.is_finite() {
                    return Err(ExprError::NonFiniteValue);
                }

                if sample.dimension() != dim0 {
                    return Err(ExprError::DimensionMismatch {
                        op: "trace",
                        lhs: dim0,
                        rhs: sample.dimension(),
                    });
                }
            }

            env.insert(name.clone(), dim0);
        }

        Ok(Self {
            times,
            signals,
            env,
        })
    }

    /// Borrow the strictly increasing sample timestamps.
    #[must_use]
    pub fn times(&self) -> &[Time] {
        &self.times
    }

    /// Borrow the per-signal sample arrays.
    #[must_use]
    pub fn signals(&self) -> &BTreeMap<String, Vec<DynQuantity>> {
        &self.signals
    }

    /// Borrow the inferred [`DimEnv`] covering every signal in this trace.
    #[must_use]
    pub const fn env(&self) -> &DimEnv {
        &self.env
    }

    /// Number of time samples in this trace.
    #[must_use]
    pub fn len(&self) -> usize {
        self.times.len()
    }

    /// Return whether this trace contains no samples.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }
}
