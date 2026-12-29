//! Signal Temporal Logic (`STL`) AST, SoA waveform traces, compiled formulas,
//! and $O(N)$ monotonic-deque quantitative robustness evaluation.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Not;

use thaum::f64::{Time, second};
use thaum::parsing::Dimension;
use thaum::{Coordinate, DynQuantity, Float, Magnitude};

use crate::ExprError;
use crate::ast::{DimEnv, TypedExpr};
use crate::vm::{CompiledExpr, CompiledExprWorkspace};

const STACK_SLOT_LIMIT: usize = 32;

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

    pub(crate) fn bounds_si(self) -> Result<(f64, f64), ExprError> {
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

    /// Compile this STL formula into a reusable [`CompiledStlFormula`] backed by
    /// SIMD register bytecode predicates and $O(N)$ monotonic-deque temporal operators.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::InvalidTimeInterval`] if any temporal operator carries an
    /// invalid [`TimeInterval`], or any [`ExprError`] raised while compiling atomic predicates.
    pub fn compile(&self) -> Result<CompiledStlFormula, ExprError> {
        CompiledStlFormula::compile(self)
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
    /// Internally compiles state predicates to SIMD bytecode and evaluates
    /// `Always`, `Eventually`, and `Until` in $O(N)$ time via monotonic deques.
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

        let compiled = CompiledStlFormula::compile(self)?;
        let soa = trace.to_soa();
        let mut out = vec![0.0; soa.len()];
        let mut ws = StlWorkspace::new();

        compiled.eval_soa_into(&soa, &mut out, &mut ws)?;

        Ok(out)
    }

    /// Compute the quantitative robustness series `ρ(φ, t_i)` directly on a compact
    /// struct-of-arrays [`StlTraceSoA`] (`8 B/sample` per channel) using compiled
    /// SIMD bytecode predicates and $O(N)$ monotonic-deque temporal operators.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::EmptyTrace`] if `trace` is empty,
    /// [`ExprError::InvalidTimeInterval`] if any temporal operator carries an
    /// invalid [`TimeInterval`], or any evaluation error raised by atomic predicates.
    pub fn robustness_series_soa(&self, trace: &StlTraceSoA) -> Result<Vec<f64>, ExprError> {
        if trace.is_empty() {
            return Err(ExprError::EmptyTrace);
        }

        let compiled = CompiledStlFormula::compile(self)?;
        let mut out = vec![0.0; trace.len()];
        let mut ws = StlWorkspace::new();

        compiled.eval_soa_into(trace, &mut out, &mut ws)?;

        Ok(out)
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

    /// Compute the quantitative robustness `ρ(φ, t_0)` on an [`StlTraceSoA`].
    ///
    /// # Errors
    ///
    /// Returns any [`ExprError`] produced by [`Self::robustness_series_soa`].
    pub fn robustness_soa(&self, trace: &StlTraceSoA) -> Result<f64, ExprError> {
        let series = self.robustness_series_soa(trace)?;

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

    /// Return `true` iff the formula is strictly satisfied at `t_0` on an [`StlTraceSoA`].
    ///
    /// # Errors
    ///
    /// Returns any [`ExprError`] produced by [`Self::robustness_soa`].
    pub fn is_satisfied_soa(&self, trace: &StlTraceSoA) -> Result<bool, ExprError> {
        Ok(self.robustness_soa(trace)? > 0.0)
    }
}

impl Not for StlFormula {
    type Output = Self;

    fn not(self) -> Self::Output {
        Self::negate(self)
    }
}

/// Contiguous canonical-SI signal channel storing `8 B/sample` (`Vec<f64>`)
/// paired with one shared physical [`Dimension`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StlSignal {
    values_si: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_dim::dim"))]
    dimension: Dimension,
}

impl StlSignal {
    /// Construct and validate a contiguous SI signal channel.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::EmptyTrace`] if `values_si` is empty, or
    /// [`ExprError::NonFiniteValue`] if any sample is non-finite.
    pub fn new(values_si: Vec<f64>, dimension: Dimension) -> Result<Self, ExprError> {
        if values_si.is_empty() {
            return Err(ExprError::EmptyTrace);
        }

        if !thaum_simd::all_finite(&values_si) {
            return Err(ExprError::NonFiniteValue);
        }

        Ok(Self {
            values_si,
            dimension,
        })
    }

    /// Construct a contiguous SI signal channel from a slice of strongly typed linear quantities.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::EmptyTrace`] if `values` is empty, or
    /// [`ExprError::NonFiniteValue`] if any sample is non-finite.
    pub fn from_quantities<Q: Coordinate<Scalar = f64>>(
        values: &[Q],
        dimension: Dimension,
    ) -> Result<Self, ExprError> {
        if values.is_empty() {
            return Err(ExprError::EmptyTrace);
        }

        let mut values_si = Vec::with_capacity(values.len());

        for &q in values {
            let v = q.into_si();
            if !v.is_finite() {
                return Err(ExprError::NonFiniteValue);
            }
            values_si.push(v);
        }

        Ok(Self {
            values_si,
            dimension,
        })
    }

    /// Construct a contiguous SI signal channel from a homogeneous slice of [`DynQuantity`].
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::EmptyTrace`] if `samples` is empty,
    /// [`ExprError::NonFiniteValue`] if any sample is non-finite, or
    /// [`ExprError::DimensionMismatch`] if samples change physical dimension.
    pub fn from_dyn_quantities(samples: &[DynQuantity]) -> Result<Self, ExprError> {
        if samples.is_empty() {
            return Err(ExprError::EmptyTrace);
        }

        let dim0 = samples[0].dimension();
        let mut values_si = Vec::with_capacity(samples.len());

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

            values_si.push(sample.si());
        }

        Ok(Self {
            values_si,
            dimension: dim0,
        })
    }

    /// Borrow the contiguous canonical-SI `f64` samples (`8 B/sample`).
    #[must_use]
    #[inline]
    pub fn values_si(&self) -> &[f64] {
        &self.values_si
    }

    /// Return the shared physical [`Dimension`] of all samples in this channel.
    #[must_use]
    #[inline]
    pub const fn dimension(&self) -> Dimension {
        self.dimension
    }

    /// Number of samples in this channel.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.values_si.len()
    }

    /// Return whether this channel contains no samples.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values_si.is_empty()
    }
}

/// Compact struct-of-arrays (`SoA`) discrete-time waveform trace storing strictly
/// increasing SI timestamps (`Vec<f64>`) and contiguous `8 B/sample` [`StlSignal`]
/// channels with one shared [`Dimension`] per channel.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StlTraceSoA {
    times_si: Vec<f64>,
    signals: BTreeMap<String, StlSignal>,
    env: DimEnv,
}

impl StlTraceSoA {
    /// Construct and validate an SoA waveform trace from typed [`Time`] timestamps
    /// and [`StlSignal`] channels.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::EmptyTrace`] if `times` is empty,
    /// [`ExprError::InvalidTimeInterval`] if timestamps are non-finite or not
    /// strictly increasing, or [`ExprError::InvalidVariableSet`] if any signal
    /// length differs from `times.len()`.
    pub fn new(times: Vec<Time>, signals: BTreeMap<String, StlSignal>) -> Result<Self, ExprError> {
        let times_si: Vec<f64> = times.iter().map(|t| t.in_unit(second)).collect();

        Self::from_si(times_si, signals)
    }

    /// Construct and validate an SoA waveform trace directly from canonical-SI
    /// timestamps in seconds and [`StlSignal`] channels.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::EmptyTrace`] if `times_si` is empty,
    /// [`ExprError::InvalidTimeInterval`] if timestamps are non-finite or not
    /// strictly increasing, or [`ExprError::InvalidVariableSet`] if any signal
    /// length differs from `times_si.len()`.
    pub fn from_si(
        times_si: Vec<f64>,
        signals: BTreeMap<String, StlSignal>,
    ) -> Result<Self, ExprError> {
        if times_si.is_empty() {
            return Err(ExprError::EmptyTrace);
        }

        let mut prev_t: Option<f64> = None;

        for &t_si in &times_si {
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

        let expected_len = times_si.len();
        let mut env = DimEnv::new();

        for (name, sig) in &signals {
            if sig.is_empty() {
                return Err(ExprError::EmptyTrace);
            }

            if sig.len() != expected_len {
                return Err(ExprError::InvalidVariableSet(
                    "signal length does not match time axis",
                ));
            }

            env.insert(name.clone(), sig.dimension());
        }

        Ok(Self {
            times_si,
            signals,
            env,
        })
    }

    /// Convert a legacy [`StlTrace`] into a compact `8 B/sample` [`StlTraceSoA`].
    #[must_use]
    pub fn from_trace(trace: &StlTrace) -> Self {
        let times_si: Vec<f64> = trace.times.iter().map(|t| t.in_unit(second)).collect();
        let mut signals = BTreeMap::new();

        for (name, samples) in &trace.signals {
            let dim = samples[0].dimension();
            let values_si: Vec<f64> = samples.iter().map(DynQuantity::si).collect();

            signals.insert(
                name.clone(),
                StlSignal {
                    values_si,
                    dimension: dim,
                },
            );
        }

        Self {
            times_si,
            signals,
            env: trace.env.clone(),
        }
    }

    /// Borrow the strictly increasing sample timestamps in seconds.
    #[must_use]
    #[inline]
    pub fn times_si(&self) -> &[f64] {
        &self.times_si
    }

    /// Borrow the map of named SoA signal channels.
    #[must_use]
    #[inline]
    pub fn signals(&self) -> &BTreeMap<String, StlSignal> {
        &self.signals
    }

    /// Look up a single SoA signal channel by name.
    #[must_use]
    #[inline]
    pub fn signal(&self, name: &str) -> Option<&StlSignal> {
        self.signals.get(name)
    }

    /// Borrow the inferred [`DimEnv`] covering every signal in this trace.
    #[must_use]
    #[inline]
    pub const fn env(&self) -> &DimEnv {
        &self.env
    }

    /// Number of time samples in this trace.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.times_si.len()
    }

    /// Return whether this trace contains no samples.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.times_si.is_empty()
    }
}

impl From<&StlTrace> for StlTraceSoA {
    fn from(trace: &StlTrace) -> Self {
        Self::from_trace(trace)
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

    /// Convert this trace into a compact `8 B/sample` struct-of-arrays [`StlTraceSoA`].
    #[must_use]
    pub fn to_soa(&self) -> StlTraceSoA {
        StlTraceSoA::from_trace(self)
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

/// Reusable scratch workspace for zero-allocation [`CompiledStlFormula`] evaluation.
///
/// Retains reusable SIMD bytecode VM register tiles, flat monotonic-deque index
/// buffers, unbounded-until scratch, and intermediate series buffers across calls.
#[derive(Clone, Debug, Default)]
pub struct StlWorkspace {
    vm: CompiledExprWorkspace,
    deque_a: Vec<usize>,
    deque_b: Vec<usize>,
    u_inf: Vec<f64>,
    stack: Vec<Vec<f64>>,
    output: Vec<f64>,
}

impl StlWorkspace {
    /// Create an empty STL evaluation workspace; buffers grow lazily on first use.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            vm: CompiledExprWorkspace::new(),
            deque_a: Vec::new(),
            deque_b: Vec::new(),
            u_inf: Vec::new(),
            stack: Vec::new(),
            output: Vec::new(),
        }
    }

    /// Pre-allocate scratch storage for evaluating `formula` on traces of up to
    /// `samples` time points with zero warm-loop heap allocations.
    #[must_use]
    pub fn for_formula(formula: &CompiledStlFormula, samples: usize) -> Self {
        let mut ws = Self::new();
        ws.prepare(formula, samples);

        ws
    }

    /// Ensure all internal buffers are sized for `formula` and traces of `samples` points.
    pub fn prepare(&mut self, formula: &CompiledStlFormula, samples: usize) {
        self.vm.ensure_capacity(formula.max_vm_regs);

        if self.deque_a.len() < samples {
            self.deque_a.resize(samples, 0);
        }

        if formula.has_until {
            if self.deque_b.len() < samples {
                self.deque_b.resize(samples, 0);
            }

            if self.u_inf.len() < samples {
                self.u_inf.resize(samples, 0.0);
            }
        }

        if self.stack.len() < formula.stack_depth {
            self.stack.resize_with(formula.stack_depth, Vec::new);
        }

        for buf in &mut self.stack[..formula.stack_depth] {
            if buf.len() < samples {
                buf.resize(samples, 0.0);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum CompiledStlNode {
    State(CompiledExpr),
    Not(Box<CompiledStlNode>),
    And(Box<CompiledStlNode>, Box<CompiledStlNode>),
    Or(Box<CompiledStlNode>, Box<CompiledStlNode>),
    Implies(Box<CompiledStlNode>, Box<CompiledStlNode>),
    Always {
        bounds: Option<(f64, f64)>,
        body: Box<CompiledStlNode>,
    },
    Eventually {
        bounds: Option<(f64, f64)>,
        body: Box<CompiledStlNode>,
    },
    Until {
        bounds: Option<(f64, f64)>,
        lhs: Box<CompiledStlNode>,
        rhs: Box<CompiledStlNode>,
    },
}

/// Pre-compiled STL formula combining fused SIMD bytecode state predicates with
/// $O(N)$ monotonic-deque sliding-window temporal operators.
///
/// Reusing a [`StlWorkspace`] across traces (for example across PVT corners or
/// Monte Carlo sweeps) evaluates the full robustness series with zero warm-loop
/// heap allocations (`alloc_count == 0`).
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledStlFormula {
    root: CompiledStlNode,
    stack_depth: usize,
    max_vm_regs: usize,
    has_until: bool,
}

impl CompiledStlFormula {
    /// Compile an [`StlFormula`] into an optimized, reusable evaluator.
    ///
    /// Purely state-level sub-formulas (any boolean combination of atomic predicates
    /// without temporal operators) are fused into single CSE-folded [`CompiledExpr`]
    /// bytecode programs. All [`TimeInterval`] bounds are validated upfront.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::InvalidTimeInterval`] if any temporal operator has an
    /// invalid [`TimeInterval`], or any [`ExprError`] raised while compiling predicates.
    pub fn compile(formula: &StlFormula) -> Result<Self, ExprError> {
        let mut max_vm_regs = 0usize;
        let mut has_until = false;
        let (root, stack_depth) = compile_node(formula, &mut max_vm_regs, &mut has_until)?;

        Ok(Self {
            root,
            stack_depth,
            max_vm_regs,
            has_until,
        })
    }

    /// Allocate a [`StlWorkspace`] pre-sized for traces of `samples` points.
    #[must_use]
    pub fn workspace(&self, samples: usize) -> StlWorkspace {
        StlWorkspace::for_formula(self, samples)
    }

    /// Evaluate the full robustness series `ρ(φ, t_i)` on `trace`, writing into `out`
    /// using reusable `workspace` buffers (zero warm-loop heap allocations).
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::EmptyTrace`] if `trace` is empty,
    /// [`ExprError::InvalidVariableSet`] if `out.len() != trace.len()`,
    /// [`ExprError::UnknownVariable`] if a referenced signal is absent,
    /// [`ExprError::DimensionMismatch`] if a signal has the wrong physical dimension,
    /// or any arithmetic/domain error raised while evaluating predicates.
    pub fn eval_soa_into(
        &self,
        trace: &StlTraceSoA,
        out: &mut [f64],
        workspace: &mut StlWorkspace,
    ) -> Result<(), ExprError> {
        if trace.is_empty() {
            return Err(ExprError::EmptyTrace);
        }

        let n = trace.len();

        if out.len() != n {
            return Err(ExprError::InvalidVariableSet(
                "output buffer length does not match trace length",
            ));
        }

        workspace.prepare(self, n);

        let times_si = trace.times_si();
        let span = times_si[n - 1] - times_si[0];

        eval_compiled_node(
            &self.root,
            times_si,
            span,
            &|name| {
                trace
                    .signal(name)
                    .map(|sig| (sig.values_si(), sig.dimension()))
            },
            out,
            0,
            workspace,
        )
    }

    /// Evaluate the initial-time robustness `ρ(φ, t_0)` on `trace` using `workspace`
    /// with zero warm-loop heap allocations.
    ///
    /// # Errors
    ///
    /// Returns any [`ExprError`] produced by [`Self::eval_soa_into`].
    pub fn robustness_soa_with(
        &self,
        trace: &StlTraceSoA,
        workspace: &mut StlWorkspace,
    ) -> Result<f64, ExprError> {
        if trace.is_empty() {
            return Err(ExprError::EmptyTrace);
        }

        let n = trace.len();
        workspace.prepare(self, n);

        if workspace.output.len() < n {
            workspace.output.resize(n, 0.0);
        }

        let mut out = core::mem::take(&mut workspace.output);
        let result = self.eval_soa_into(trace, &mut out[..n], workspace);
        let rho0 = out[0];
        workspace.output = out;

        result.map(|()| rho0)
    }
}

fn compile_node(
    formula: &StlFormula,
    max_vm_regs: &mut usize,
    has_until: &mut bool,
) -> Result<(CompiledStlNode, usize), ExprError> {
    if let Some(fused) = CompiledExpr::compile_state_formula(formula)? {
        *max_vm_regs = (*max_vm_regs).max(fused.required_workspace_regs());

        return Ok((CompiledStlNode::State(fused), 0));
    }

    match formula {
        StlFormula::Atomic(pred) => {
            let compiled = CompiledExpr::compile_predicate(pred)?;
            *max_vm_regs = (*max_vm_regs).max(compiled.required_workspace_regs());

            Ok((CompiledStlNode::State(compiled), 0))
        }
        StlFormula::Not(inner) => {
            let (node, depth) = compile_node(inner, max_vm_regs, has_until)?;

            Ok((CompiledStlNode::Not(Box::new(node)), depth))
        }
        StlFormula::And(lhs, rhs) => {
            let (l, dl) = compile_node(lhs, max_vm_regs, has_until)?;
            let (r, dr) = compile_node(rhs, max_vm_regs, has_until)?;

            Ok((
                CompiledStlNode::And(Box::new(l), Box::new(r)),
                dl.max(dr + 1),
            ))
        }
        StlFormula::Or(lhs, rhs) => {
            let (l, dl) = compile_node(lhs, max_vm_regs, has_until)?;
            let (r, dr) = compile_node(rhs, max_vm_regs, has_until)?;

            Ok((
                CompiledStlNode::Or(Box::new(l), Box::new(r)),
                dl.max(dr + 1),
            ))
        }
        StlFormula::Implies(lhs, rhs) => {
            let (l, dl) = compile_node(lhs, max_vm_regs, has_until)?;
            let (r, dr) = compile_node(rhs, max_vm_regs, has_until)?;

            Ok((
                CompiledStlNode::Implies(Box::new(l), Box::new(r)),
                dl.max(dr + 1),
            ))
        }
        StlFormula::Always { interval, body } => {
            let bounds = interval.map(TimeInterval::bounds_si).transpose()?;
            let (b, db) = compile_node(body, max_vm_regs, has_until)?;

            Ok((
                CompiledStlNode::Always {
                    bounds,
                    body: Box::new(b),
                },
                db + 1,
            ))
        }
        StlFormula::Eventually { interval, body } => {
            let bounds = interval.map(TimeInterval::bounds_si).transpose()?;
            let (b, db) = compile_node(body, max_vm_regs, has_until)?;

            Ok((
                CompiledStlNode::Eventually {
                    bounds,
                    body: Box::new(b),
                },
                db + 1,
            ))
        }
        StlFormula::Until { interval, lhs, rhs } => {
            let bounds = interval.map(TimeInterval::bounds_si).transpose()?;
            let (l, dl) = compile_node(lhs, max_vm_regs, has_until)?;
            let (r, dr) = compile_node(rhs, max_vm_regs, has_until)?;
            *has_until = true;

            Ok((
                CompiledStlNode::Until {
                    bounds,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                },
                (dl + 1).max(dr + 2),
            ))
        }
    }
}

type SignalLookup<'a> = dyn Fn(&str) -> Option<(&'a [f64], Dimension)> + 'a;

fn eval_compiled_node<'a>(
    node: &CompiledStlNode,
    times_si: &[f64],
    span: f64,
    lookup: &SignalLookup<'a>,
    out: &mut [f64],
    depth: usize,
    ws: &mut StlWorkspace,
) -> Result<(), ExprError> {
    let n = times_si.len();

    match node {
        CompiledStlNode::State(expr) => {
            let k = expr.num_vars();

            if k <= STACK_SLOT_LIMIT {
                let mut slots: [&[f64]; STACK_SLOT_LIMIT] = [&[]; STACK_SLOT_LIMIT];

                for (idx, (name, &expected_dim)) in
                    expr.var_names().iter().zip(expr.var_dims()).enumerate()
                {
                    let Some((slice, actual_dim)) = lookup(name.as_str()) else {
                        return Err(ExprError::UnknownVariable(name.clone()));
                    };

                    if actual_dim != expected_dim {
                        return Err(ExprError::DimensionMismatch {
                            op: "var",
                            lhs: expected_dim,
                            rhs: actual_dim,
                        });
                    }

                    slots[idx] = slice;
                }

                expr.eval_slice_into(&slots[..k], out, &mut ws.vm)
            } else {
                let mut slots = Vec::with_capacity(k);
                expr.bind_slots(lookup, &mut slots)?;
                expr.eval_slice_into(&slots, out, &mut ws.vm)
            }
        }
        CompiledStlNode::Not(inner) => {
            eval_compiled_node(inner, times_si, span, lookup, out, depth, ws)?;

            for v in out.iter_mut() {
                *v = -*v;
            }

            Ok(())
        }
        CompiledStlNode::And(lhs, rhs) => {
            eval_compiled_node(lhs, times_si, span, lookup, out, depth, ws)?;

            let mut rhs_buf = core::mem::take(&mut ws.stack[depth]);
            let res = eval_compiled_node(
                rhs,
                times_si,
                span,
                lookup,
                &mut rhs_buf[..n],
                depth + 1,
                ws,
            );

            if res.is_ok() {
                for (a, &b) in out.iter_mut().zip(&rhs_buf[..n]) {
                    *a = Float::min(*a, b);
                }
            }

            ws.stack[depth] = rhs_buf;
            res
        }
        CompiledStlNode::Or(lhs, rhs) => {
            eval_compiled_node(lhs, times_si, span, lookup, out, depth, ws)?;

            let mut rhs_buf = core::mem::take(&mut ws.stack[depth]);
            let res = eval_compiled_node(
                rhs,
                times_si,
                span,
                lookup,
                &mut rhs_buf[..n],
                depth + 1,
                ws,
            );

            if res.is_ok() {
                for (a, &b) in out.iter_mut().zip(&rhs_buf[..n]) {
                    *a = Float::max(*a, b);
                }
            }

            ws.stack[depth] = rhs_buf;
            res
        }
        CompiledStlNode::Implies(lhs, rhs) => {
            eval_compiled_node(lhs, times_si, span, lookup, out, depth, ws)?;

            let mut rhs_buf = core::mem::take(&mut ws.stack[depth]);
            let res = eval_compiled_node(
                rhs,
                times_si,
                span,
                lookup,
                &mut rhs_buf[..n],
                depth + 1,
                ws,
            );

            if res.is_ok() {
                for (a, &b) in out.iter_mut().zip(&rhs_buf[..n]) {
                    *a = Float::max(-*a, b);
                }
            }

            ws.stack[depth] = rhs_buf;
            res
        }
        CompiledStlNode::Always { bounds, body } => {
            let mut body_buf = core::mem::take(&mut ws.stack[depth]);
            let res = eval_compiled_node(
                body,
                times_si,
                span,
                lookup,
                &mut body_buf[..n],
                depth + 1,
                ws,
            );

            if res.is_ok() {
                sliding_extrema_o_n::<true>(
                    times_si,
                    &body_buf[..n],
                    *bounds,
                    span,
                    out,
                    &mut ws.deque_a[..n],
                );
            }

            ws.stack[depth] = body_buf;
            res
        }
        CompiledStlNode::Eventually { bounds, body } => {
            let mut body_buf = core::mem::take(&mut ws.stack[depth]);
            let res = eval_compiled_node(
                body,
                times_si,
                span,
                lookup,
                &mut body_buf[..n],
                depth + 1,
                ws,
            );

            if res.is_ok() {
                sliding_extrema_o_n::<false>(
                    times_si,
                    &body_buf[..n],
                    *bounds,
                    span,
                    out,
                    &mut ws.deque_a[..n],
                );
            }

            ws.stack[depth] = body_buf;
            res
        }
        CompiledStlNode::Until { bounds, lhs, rhs } => {
            let mut lhs_buf = core::mem::take(&mut ws.stack[depth]);
            let res_l = eval_compiled_node(
                lhs,
                times_si,
                span,
                lookup,
                &mut lhs_buf[..n],
                depth + 1,
                ws,
            );

            if res_l.is_err() {
                ws.stack[depth] = lhs_buf;
                return res_l;
            }

            let mut rhs_buf = core::mem::take(&mut ws.stack[depth + 1]);
            let res_r = eval_compiled_node(
                rhs,
                times_si,
                span,
                lookup,
                &mut rhs_buf[..n],
                depth + 2,
                ws,
            );

            if res_r.is_ok() {
                sliding_until_o_n(
                    times_si,
                    &lhs_buf[..n],
                    &rhs_buf[..n],
                    *bounds,
                    span,
                    out,
                    &mut ws.deque_a[..n],
                    &mut ws.deque_b[..n],
                    &mut ws.u_inf[..n],
                );
            }

            ws.stack[depth + 1] = rhs_buf;
            ws.stack[depth] = lhs_buf;
            res_r
        }
    }
}

/// Advance monotonic window cursors `(raw_start, raw_end)` to the exact contiguous
/// sample range `[w_start, w_end)` for sample `i`, matching the legacy binary-search
/// boundary and nearest-sample fallback semantics bit-for-bit.
#[inline(always)]
fn advance_window(
    times_si: &[f64],
    i: usize,
    start: f64,
    end: f64,
    span: f64,
    raw_start: &mut usize,
    raw_end: &mut usize,
) -> (usize, usize, Option<usize>) {
    let n = times_si.len();
    let t_i = times_si[i];
    let lo = t_i + start;
    let hi = t_i + end;
    let tol = 1e-12 * span + 16.0 * f64::EPSILON * (Magnitude::abs(t_i) + end);
    let lo_bound = lo - tol;
    let hi_bound = hi + tol;

    if *raw_start < i {
        *raw_start = i;
    }

    if *raw_start > i && times_si[*raw_start - 1] >= lo_bound {
        *raw_start = i + times_si[i..].partition_point(|&t| t < lo_bound);
    }

    while *raw_start < n && times_si[*raw_start] < lo_bound {
        *raw_start += 1;
    }

    if *raw_end < i {
        *raw_end = i;
    }

    if *raw_end > i && times_si[*raw_end - 1] > hi_bound {
        *raw_end = i + times_si[i..].partition_point(|&t| t <= hi_bound);
    }

    while *raw_end < n && times_si[*raw_end] <= hi_bound {
        *raw_end += 1;
    }

    let rs = *raw_start;
    let re = *raw_end;

    if rs < re {
        return (rs, re, None);
    }

    if rs >= n {
        return (n - 1, n, Some(n - 1));
    }

    if rs == i {
        return (i, i + 1, Some(i));
    }

    let left = rs - 1;
    let right = rs;
    let dist_left = lo - times_si[left];
    let dist_right = times_si[right] - hi;

    if dist_left < dist_right {
        (left, left + 1, Some(left))
    } else {
        (right, right + 1, Some(right))
    }
}

/// Lemire / Donzé–Ferrère–Maler $O(N)$ monotonic-deque sliding minimum (`IS_MIN = true`)
/// or maximum (`IS_MIN = false`) handling arbitrary uniform and non-uniform timestamps.
fn sliding_extrema_o_n<const IS_MIN: bool>(
    times_si: &[f64],
    body: &[f64],
    bounds: Option<(f64, f64)>,
    span: f64,
    out: &mut [f64],
    deque: &mut [usize],
) {
    let n = body.len();

    let Some((start, end)) = bounds else {
        out[n - 1] = body[n - 1];

        for i in (0..n - 1).rev() {
            out[i] = if IS_MIN {
                Float::min(body[i], out[i + 1])
            } else {
                Float::max(body[i], out[i + 1])
            };
        }

        return;
    };

    let mut head = 0usize;
    let mut tail = 0usize;
    let mut pushed = 0usize;
    let mut raw_start = 0usize;
    let mut raw_end = 0usize;
    let mut prev_w_start = 0usize;

    for (i, dst) in out[..n].iter_mut().enumerate() {
        let (w_start, w_end, fallback) =
            advance_window(times_si, i, start, end, span, &mut raw_start, &mut raw_end);

        if let Some(k) = fallback {
            *dst = body[k];
            continue;
        }

        if w_start < prev_w_start || pushed < w_start {
            head = 0;
            tail = 0;
            pushed = w_start;
        }
        prev_w_start = w_start;

        while pushed < w_end {
            let v = body[pushed];

            if IS_MIN {
                while tail > head && body[deque[tail - 1]] >= v {
                    tail -= 1;
                }
            } else {
                while tail > head && body[deque[tail - 1]] <= v {
                    tail -= 1;
                }
            }

            deque[tail] = pushed;
            tail += 1;
            pushed += 1;
        }

        while head < tail && deque[head] < w_start {
            head += 1;
        }

        *dst = body[deque[head]];
    }
}

/// Exact $O(N)$ sliding-window `Until` (`lhs U_I rhs`) over arbitrary uniform or
/// non-uniform timestamps using the identity:
///
/// `max_{j in [L_i, R_i)} min(b_j, min_{k=i..=j} a_k)
///   == min(min_{k=i..=L_i} a_k, max_{j in [L_i, R_i)} b_j, U_inf[L_i])`
///
/// where `U_inf` is the unbounded Until series computed in a single backward pass.
#[allow(clippy::too_many_arguments)]
fn sliding_until_o_n(
    times_si: &[f64],
    lhs: &[f64],
    rhs: &[f64],
    bounds: Option<(f64, f64)>,
    span: f64,
    out: &mut [f64],
    deque_p: &mut [usize],
    deque_f: &mut [usize],
    u_inf: &mut [f64],
) {
    let n = lhs.len();

    let Some((start, end)) = bounds else {
        out[n - 1] = Float::min(lhs[n - 1], rhs[n - 1]);

        for i in (0..n - 1).rev() {
            out[i] = Float::min(lhs[i], Float::max(rhs[i], out[i + 1]));
        }

        return;
    };

    // 1. Unbounded Until `U_inf[l] = max_{j >= l} min(rhs[j], min_{k=l..=j} lhs[k])`.
    u_inf[n - 1] = Float::min(lhs[n - 1], rhs[n - 1]);

    for l in (0..n - 1).rev() {
        u_inf[l] = Float::min(lhs[l], Float::max(rhs[l], u_inf[l + 1]));
    }

    // 2. Two synchronized monotonic deques:
    //    - `deque_p`: sliding minimum of `lhs` over `[i, w_start]` (inclusive)
    //    - `deque_f`: sliding maximum of `rhs` over `[w_start, w_end)`
    let mut head_p = 0usize;
    let mut tail_p = 0usize;
    let mut pushed_p = 0usize;

    let mut head_f = 0usize;
    let mut tail_f = 0usize;
    let mut pushed_f = 0usize;

    let mut raw_start = 0usize;
    let mut raw_end = 0usize;
    let mut prev_f_start = 0usize;

    for (i, dst) in out[..n].iter_mut().enumerate() {
        let (w_start, w_end, fallback) =
            advance_window(times_si, i, start, end, span, &mut raw_start, &mut raw_end);

        // Maintain `P_i = min(lhs[i..=w_start])`.
        let p_end = w_start + 1;

        if pushed_p < i || p_end < pushed_p {
            head_p = 0;
            tail_p = 0;
            pushed_p = i;
        }

        while pushed_p < p_end {
            let v = lhs[pushed_p];

            while tail_p > head_p && lhs[deque_p[tail_p - 1]] >= v {
                tail_p -= 1;
            }

            deque_p[tail_p] = pushed_p;
            tail_p += 1;
            pushed_p += 1;
        }

        while head_p < tail_p && deque_p[head_p] < i {
            head_p += 1;
        }

        let p_i = lhs[deque_p[head_p]];

        // Maintain `F_i = max(rhs[w_start..w_end])`.
        let f_i = if let Some(k) = fallback {
            rhs[k]
        } else {
            if w_start < prev_f_start || pushed_f < w_start {
                head_f = 0;
                tail_f = 0;
                pushed_f = w_start;
            }
            prev_f_start = w_start;

            while pushed_f < w_end {
                let v = rhs[pushed_f];

                while tail_f > head_f && rhs[deque_f[tail_f - 1]] <= v {
                    tail_f -= 1;
                }

                deque_f[tail_f] = pushed_f;
                tail_f += 1;
                pushed_f += 1;
            }

            while head_f < tail_f && deque_f[head_f] < w_start {
                head_f += 1;
            }

            rhs[deque_f[head_f]]
        };

        *dst = Float::min(Float::min(p_i, f_i), u_inf[w_start]);
    }
}
