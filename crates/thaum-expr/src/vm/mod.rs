//! Register/SSA bytecode compiler and L1-tiled SIMD virtual machine for
//! dimension-checked [`TypedExpr`] expressions and state-level STL predicates.
//!
//! Compiles validated ASTs into a flat, CSE-folded register bytecode program
//! operating directly on canonical-SI `&[f64]` slices bound once by variable
//! slot index, executing in L1-resident tiles (`512` samples per tile) over
//! `thaum-simd` and `broomstick-simd` with zero warm-loop heap allocations.

use alloc::string::String;
use alloc::vec::Vec;

use thaum::parsing::Dimension;
use thaum::{Elementary, Float};

use crate::ExprError;
use crate::ast::TypedExpr;
mod compiler;

use crate::stl::{StlFormula, StlPredicate};
use compiler::IrBuilder;

/// Number of `f64` samples per L1-resident VM register tile (`512 × 8 B = 4 KiB`).
pub const VM_TILE_LEN: usize = 512;

const LOG10_E: f64 = core::f64::consts::LOG10_E;

/// Reusable tile register workspace for [`CompiledExpr::eval_slice_into`].
///
/// Once warmed to at least `expr.num_regs()` (plus trig scratch when required),
/// subsequent evaluations perform zero heap allocations (`alloc_count == 0`).
#[derive(Clone, Debug, Default)]
pub struct CompiledExprWorkspace {
    regs: Vec<[f64; VM_TILE_LEN]>,
}

impl CompiledExprWorkspace {
    /// Create an empty workspace; storage grows lazily on first evaluation.
    #[must_use]
    pub const fn new() -> Self {
        Self { regs: Vec::new() }
    }

    /// Pre-allocate enough tile registers to evaluate `expr` with zero warm allocations.
    #[must_use]
    pub fn for_expr(expr: &CompiledExpr) -> Self {
        let mut ws = Self::new();
        ws.ensure_capacity(expr.required_workspace_regs());

        ws
    }

    /// Ensure at least `reg_count` L1 tile registers are allocated.
    pub fn ensure_capacity(&mut self, reg_count: usize) {
        if self.regs.len() < reg_count {
            self.regs.resize(reg_count, [0.0; VM_TILE_LEN]);
        }
    }

    /// Number of allocated L1 tile registers currently retained by this workspace.
    #[must_use]
    pub fn reg_capacity(&self) -> usize {
        self.regs.len()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Source {
    Input(u16),
    Reg(u16),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Op {
    LoadConst(f64),
    Add(Source, Source),
    Sub(Source, Source),
    Mul(Source, Source),
    Div(Source, Source),
    Fma(Source, Source, Source),
    Axpy(f64, Source, Source),
    Affine(Source, f64, f64),
    AddConst(Source, f64),
    SubConst(Source, f64),
    ConstSub(f64, Source),
    Scale(Source, f64),
    DivConst(Source, f64),
    ConstDiv(f64, Source),
    Neg(Source),
    Abs(Source),
    Min(Source, Source),
    Max(Source, Source),
    Sqrt(Source),
    Exp(Source),
    Ln(Source),
    Log10(Source),
    Db20(Source),
    Db10(Source),
    Sin(Source),
    Cos(Source),
    Tan(Source),
    PowInt(Source, i32),
    Pow(Source, Source),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Instruction {
    pub(super) dst: u16,
    pub(super) op: Op,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum OutputSource {
    Const(f64),
    Input(u16),
    Reg(u16),
}

/// Flat, CSE-folded register bytecode program compiled from a unit-checked
/// [`TypedExpr`] or state-level [`StlPredicate`]/[`StlFormula`].
///
/// Variables are bound once by dense slot index (`0..self.num_vars()`) to
/// canonical-SI `&[f64]` slices, eliminating per-sample `BTreeMap` lookups
/// and boxed AST recursion.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledExpr {
    pub(super) var_names: Vec<String>,
    pub(super) var_dims: Vec<Dimension>,
    pub(super) dimension: Dimension,
    pub(super) instructions: Vec<Instruction>,
    pub(super) output: OutputSource,
    pub(super) num_regs: usize,
    pub(super) needs_trig_scratch: bool,
}

impl CompiledExpr {
    /// Compile a dimension-checked [`TypedExpr`] into a CSE-folded register bytecode program.
    ///
    /// Performs algebraic simplification, hash-consed common subexpression elimination,
    /// FMA/AXPY/affine peephole fusion, dead-code elimination, and linear-scan register
    /// reuse across L1 tiles.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::UnknownVariable`] if an AST variable is missing from
    /// `expr.env()`, [`ExprError::NonFiniteValue`] if a constant is non-finite, or
    /// [`ExprError::InvalidVariableSet`] if the expression exceeds `u16::MAX` variables
    /// or virtual registers.
    pub fn compile(expr: &TypedExpr) -> Result<Self, ExprError> {
        let simplified = expr.simplify();
        let mut builder = IrBuilder::new();
        let root = builder.lower_expr(simplified.expr(), simplified.env())?;

        builder.finalize(root, simplified.dimension())
    }

    /// Compile an atomic [`StlPredicate`] directly into a single CSE-folded
    /// bytecode program computing its signed SI robustness margin (`lhs - rhs`
    /// for `>=`/`>`, `rhs - lhs` for `<=`/`<`).
    ///
    /// # Errors
    ///
    /// Returns [`ExprError`] if compiling either side fails.
    pub fn compile_predicate(pred: &StlPredicate) -> Result<Self, ExprError> {
        let mut builder = IrBuilder::new();
        let root = builder.lower_predicate(pred)?;

        builder.finalize(root, pred.dimension())
    }

    /// Attempt to compile a purely state-level (non-temporal) [`StlFormula`]
    /// (`Atomic`, `Not`, `And`, `Or`, `Implies`) into one fused bytecode program
    /// using SIMD `Min`, `Max`, and `Neg` instructions.
    ///
    /// Returns `Ok(None)` if `formula` contains any temporal operator
    /// (`Always`, `Eventually`, or `Until`).
    ///
    /// # Errors
    ///
    /// Returns [`ExprError`] if any underlying atomic predicate fails compilation.
    pub fn compile_state_formula(formula: &StlFormula) -> Result<Option<Self>, ExprError> {
        if has_temporal_operator(formula) {
            return Ok(None);
        }

        let mut builder = IrBuilder::new();
        let root = builder.lower_state_formula(formula)?;

        Ok(Some(builder.finalize(root, Dimension::DIMENSIONLESS)?))
    }

    /// Allocate a [`CompiledExprWorkspace`] sized for zero-allocation execution of `self`.
    #[must_use]
    pub fn workspace(&self) -> CompiledExprWorkspace {
        CompiledExprWorkspace::for_expr(self)
    }

    /// Return the inferred physical [`Dimension`] of this compiled expression.
    #[must_use]
    pub const fn dimension(&self) -> Dimension {
        self.dimension
    }

    /// Ordered variable names expected in the `inputs` slice passed to [`Self::eval_slice_into`].
    #[must_use]
    pub fn var_names(&self) -> &[String] {
        &self.var_names
    }

    /// Expected physical [`Dimension`] for each variable slot in [`Self::var_names`].
    #[must_use]
    pub fn var_dims(&self) -> &[Dimension] {
        &self.var_dims
    }

    /// Look up the dense slot index of variable `name`, if referenced by this program.
    #[must_use]
    pub fn var_slot(&self, name: &str) -> Option<usize> {
        self.var_names
            .binary_search_by(|candidate| candidate.as_str().cmp(name))
            .ok()
    }

    /// Number of bound input variable slots.
    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.var_names.len()
    }

    /// Number of physical L1 tile registers used by this program.
    #[must_use]
    pub const fn num_regs(&self) -> usize {
        self.num_regs
    }

    /// Number of bytecode instructions emitted after CSE, fusion, and DCE.
    #[must_use]
    pub fn instruction_count(&self) -> usize {
        self.instructions.len()
    }

    pub(crate) const fn required_workspace_regs(&self) -> usize {
        self.num_regs + if self.needs_trig_scratch { 1 } else { 0 }
    }

    /// Bind variable slices by name into a reusable `out_slots` buffer, checking that
    /// every referenced variable exists and matches its declared physical [`Dimension`].
    ///
    /// Performs zero heap allocations once `out_slots.capacity() >= self.num_vars()`.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::UnknownVariable`] if a required variable is absent, or
    /// [`ExprError::DimensionMismatch`] if a bound slice has an incompatible dimension.
    pub fn bind_slots<'a>(
        &self,
        lookup: impl Fn(&str) -> Option<(&'a [f64], Dimension)>,
        out_slots: &mut Vec<&'a [f64]>,
    ) -> Result<(), ExprError> {
        out_slots.clear();

        for (name, &expected_dim) in self.var_names.iter().zip(&self.var_dims) {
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

            out_slots.push(slice);
        }

        Ok(())
    }

    /// Evaluate the bytecode program over canonical-SI `inputs` slices, writing
    /// results into `out` in L1-resident tiles (`512` samples per tile).
    ///
    /// `inputs[slot]` must correspond to `self.var_names()[slot]` and every slice
    /// must have length `out.len()`. Warm calls with a pre-sized `workspace` perform
    /// zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::InvalidVariableSet`] if `inputs.len() != self.num_vars()`
    /// or any input slice length differs from `out.len()`, [`ExprError::DivisionByZero`]
    /// on division by zero or negative power of zero, [`ExprError::DomainError`] on
    /// out-of-domain elementary arguments, or [`ExprError::NonFiniteValue`] if any
    /// input, intermediate, or output sample is non-finite.
    pub fn eval_slice_into(
        &self,
        inputs: &[&[f64]],
        out: &mut [f64],
        workspace: &mut CompiledExprWorkspace,
    ) -> Result<(), ExprError> {
        if inputs.len() != self.var_names.len() {
            return Err(ExprError::InvalidVariableSet(
                "input slice count does not match compiled variable slots",
            ));
        }

        let n = out.len();

        for &slice in inputs {
            if slice.len() != n {
                return Err(ExprError::InvalidVariableSet(
                    "input slice length does not match output buffer length",
                ));
            }
        }

        if n == 0 {
            return Ok(());
        }

        match self.output {
            OutputSource::Const(c) => {
                if !c.is_finite() {
                    return Err(ExprError::NonFiniteValue);
                }

                out.fill(c);
                return Ok(());
            }
            OutputSource::Input(slot) => {
                let src = inputs[usize::from(slot)];

                if !thaum_simd::all_finite(src) {
                    return Err(ExprError::NonFiniteValue);
                }

                out.copy_from_slice(src);
                return Ok(());
            }
            OutputSource::Reg(_) => {}
        }

        workspace.ensure_capacity(self.required_workspace_regs());

        let (regs_slice, trig_tail) = workspace.regs.split_at_mut(self.num_regs);
        let inst_count = self.instructions.len();
        let last_idx = inst_count - 1;
        let mut tile_start = 0usize;

        while tile_start < n {
            let tile_end = (tile_start + VM_TILE_LEN).min(n);
            let tile_len = tile_end - tile_start;

            for &slice in inputs {
                if !thaum_simd::all_finite(&slice[tile_start..tile_end]) {
                    return Err(ExprError::NonFiniteValue);
                }
            }

            for inst in &self.instructions[..last_idx] {
                let dst_idx = usize::from(inst.dst);
                let (before, from_dst) = regs_slice.split_at_mut(dst_idx);
                let (dst_tile, after) =
                    from_dst
                        .split_first_mut()
                        .ok_or(ExprError::InvalidVariableSet(
                            "invalid bytecode register index",
                        ))?;

                let trig_scratch = trig_tail.first_mut().map(|buf| &mut buf[..tile_len]);

                exec_op(
                    inst.op,
                    inputs,
                    tile_start,
                    tile_len,
                    dst_idx,
                    before,
                    after,
                    &mut dst_tile[..tile_len],
                    trig_scratch,
                )?;
            }

            let last_inst = self.instructions[last_idx];
            let trig_scratch = trig_tail.first_mut().map(|buf| &mut buf[..tile_len]);

            exec_op(
                last_inst.op,
                inputs,
                tile_start,
                tile_len,
                self.num_regs,
                regs_slice,
                &[],
                &mut out[tile_start..tile_end],
                trig_scratch,
            )?;

            tile_start = tile_end;
        }

        Ok(())
    }
}

#[inline(always)]
fn resolve_source<'a>(
    src: Source,
    inputs: &'a [&'a [f64]],
    tile_start: usize,
    tile_len: usize,
    dst_idx: usize,
    before: &'a [[f64; VM_TILE_LEN]],
    after: &'a [[f64; VM_TILE_LEN]],
) -> &'a [f64] {
    match src {
        Source::Input(slot) => &inputs[usize::from(slot)][tile_start..tile_start + tile_len],
        Source::Reg(reg) => {
            let r = usize::from(reg);

            if r < dst_idx {
                &before[r][..tile_len]
            } else {
                &after[r - dst_idx - 1][..tile_len]
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn exec_op(
    op: Op,
    inputs: &[&[f64]],
    tile_start: usize,
    tile_len: usize,
    dst_idx: usize,
    before: &[[f64; VM_TILE_LEN]],
    after: &[[f64; VM_TILE_LEN]],
    dst: &mut [f64],
    trig_scratch: Option<&mut [f64]>,
) -> Result<(), ExprError> {
    let pick =
        |src: Source| resolve_source(src, inputs, tile_start, tile_len, dst_idx, before, after);

    match op {
        Op::LoadConst(c) => {
            if !c.is_finite() {
                return Err(ExprError::NonFiniteValue);
            }

            dst.fill(c);
        }
        Op::Add(a, b) => {
            let sa = pick(a);
            let sb = pick(b);
            let _ = thaum_simd::add_slice(sa, sb, dst);

            if !thaum_simd::all_finite(dst) {
                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::Sub(a, b) => {
            let sa = pick(a);
            let sb = pick(b);
            let _ = thaum_simd::sub_slice(sa, sb, dst);

            if !thaum_simd::all_finite(dst) {
                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::Mul(a, b) => {
            let sa = pick(a);
            let sb = pick(b);
            let _ = thaum_simd::mul_into(sa, sb, dst);

            if !thaum_simd::all_finite(dst) {
                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::Div(a, b) => {
            let sa = pick(a);
            let sb = pick(b);
            let _ = thaum_simd::div_into(sa, sb, dst);

            if !thaum_simd::all_finite(dst) {
                if sb.contains(&0.0) {
                    return Err(ExprError::DivisionByZero);
                }

                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::Fma(a, b, c) => {
            let sa = pick(a);
            let sb = pick(b);
            let sc = pick(c);
            let _ = thaum_simd::fma_into(sa, sb, sc, dst);

            if !thaum_simd::all_finite(dst) {
                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::Axpy(alpha, x, y) => {
            let sx = pick(x);
            let sy = pick(y);
            let _ = thaum_simd::axpy_into(alpha, sx, sy, dst);

            if !thaum_simd::all_finite(dst) {
                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::Affine(x, scale, offset) => {
            let sx = pick(x);
            let _ = broomstick_simd::affine_into(sx, dst, scale, offset);

            if !thaum_simd::all_finite(dst) {
                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::AddConst(x, c) => {
            let sx = pick(x);

            for (&v, d) in sx.iter().zip(dst.iter_mut()) {
                *d = v + c;
            }

            if !thaum_simd::all_finite(dst) {
                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::SubConst(x, c) => {
            let sx = pick(x);

            for (&v, d) in sx.iter().zip(dst.iter_mut()) {
                *d = v - c;
            }

            if !thaum_simd::all_finite(dst) {
                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::ConstSub(c, x) => {
            let sx = pick(x);

            for (&v, d) in sx.iter().zip(dst.iter_mut()) {
                *d = c - v;
            }

            if !thaum_simd::all_finite(dst) {
                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::Scale(x, c) => {
            let sx = pick(x);
            let _ = broomstick_simd::scale_into(sx, dst, c);

            if !thaum_simd::all_finite(dst) {
                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::DivConst(x, c) => {
            if c == 0.0 {
                return Err(ExprError::DivisionByZero);
            }

            let sx = pick(x);
            let _ = broomstick_simd::divide_into(sx, dst, c);

            if !thaum_simd::all_finite(dst) {
                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::ConstDiv(c, x) => {
            let sx = pick(x);

            for (&v, d) in sx.iter().zip(dst.iter_mut()) {
                *d = c / v;
            }

            if !thaum_simd::all_finite(dst) {
                if sx.contains(&0.0) {
                    return Err(ExprError::DivisionByZero);
                }

                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::Neg(x) => {
            let sx = pick(x);
            let _ = thaum_simd::neg_slice(sx, dst);
        }
        Op::Abs(x) => {
            let sx = pick(x);
            let _ = thaum_simd::abs_slice(sx, dst);
        }
        Op::Min(a, b) => {
            let sa = pick(a);
            let sb = pick(b);
            let _ = thaum_simd::min_slice(sa, sb, dst);
        }
        Op::Max(a, b) => {
            let sa = pick(a);
            let sb = pick(b);
            let _ = thaum_simd::max_slice(sa, sb, dst);
        }
        Op::Sqrt(x) => {
            let sx = pick(x);
            let _ = thaum_simd::sqrt_slice_f64(sx, dst);

            if !thaum_simd::all_finite(dst) {
                if sx.iter().any(|&v| v < 0.0) {
                    return Err(ExprError::DomainError(
                        "sqrt requires a non-negative argument",
                    ));
                }

                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::Exp(x) => {
            let sx = pick(x);
            let _ = broomstick_simd::elem::exp_into(sx, dst);

            if !thaum_simd::all_finite(dst) {
                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::Ln(x) => {
            let sx = pick(x);
            let _ = broomstick_simd::elem::ln_into(sx, dst);

            if !thaum_simd::all_finite(dst) {
                if sx.iter().any(|&v| v <= 0.0) {
                    return Err(ExprError::DomainError("ln requires a positive argument"));
                }

                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::Log10(x) => {
            let sx = pick(x);
            let _ = broomstick_simd::elem::ln_into(sx, dst);

            if !thaum_simd::all_finite(dst) {
                if sx.iter().any(|&v| v <= 0.0) {
                    return Err(ExprError::DomainError("log10 requires a positive argument"));
                }

                return Err(ExprError::NonFiniteValue);
            }

            for d in dst.iter_mut() {
                *d *= LOG10_E;
            }
        }
        Op::Db20(x) => {
            let sx = pick(x);
            let _ = broomstick_simd::elem::ln_into(sx, dst);

            if !thaum_simd::all_finite(dst) {
                if sx.iter().any(|&v| v <= 0.0) {
                    return Err(ExprError::DomainError("db20 requires a positive argument"));
                }

                return Err(ExprError::NonFiniteValue);
            }

            let factor = 20.0 * LOG10_E;
            for d in dst.iter_mut() {
                *d *= factor;
            }
        }
        Op::Db10(x) => {
            let sx = pick(x);
            let _ = broomstick_simd::elem::ln_into(sx, dst);

            if !thaum_simd::all_finite(dst) {
                if sx.iter().any(|&v| v <= 0.0) {
                    return Err(ExprError::DomainError("db10 requires a positive argument"));
                }

                return Err(ExprError::NonFiniteValue);
            }

            let factor = 10.0 * LOG10_E;
            for d in dst.iter_mut() {
                *d *= factor;
            }
        }
        Op::Sin(x) => {
            let sx = pick(x);
            let cos_scratch = trig_scratch.ok_or(ExprError::InvalidVariableSet(
                "missing trig scratch register",
            ))?;
            let _ = broomstick_simd::elem::sin_cos_into(sx, dst, cos_scratch);

            if !thaum_simd::all_finite(dst) {
                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::Cos(x) => {
            let sx = pick(x);
            let sin_scratch = trig_scratch.ok_or(ExprError::InvalidVariableSet(
                "missing trig scratch register",
            ))?;
            let _ = broomstick_simd::elem::sin_cos_into(sx, sin_scratch, dst);

            if !thaum_simd::all_finite(dst) {
                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::Tan(x) => {
            let sx = pick(x);

            for (&v, d) in sx.iter().zip(dst.iter_mut()) {
                let out = Elementary::tan(v);
                if !out.is_finite() {
                    return Err(ExprError::DomainError("tan pole encountered"));
                }
                *d = out;
            }
        }
        Op::PowInt(x, k) => {
            let sx = pick(x);

            if k < 0 && sx.contains(&0.0) {
                return Err(ExprError::DivisionByZero);
            }

            for (&v, d) in sx.iter().zip(dst.iter_mut()) {
                *d = Elementary::powi(v, k);
            }

            if !thaum_simd::all_finite(dst) {
                return Err(ExprError::NonFiniteValue);
            }
        }
        Op::Pow(a, b) => {
            let sa = pick(a);
            let sb = pick(b);

            for ((&base, &exp), d) in sa.iter().zip(sb).zip(dst.iter_mut()) {
                let val = eval_pow_scalar(base, exp)?;
                if !val.is_finite() {
                    return Err(ExprError::NonFiniteValue);
                }
                *d = val;
            }
        }
    }

    Ok(())
}

#[inline]
pub(super) fn eval_pow_scalar(base: f64, exp: f64) -> Result<f64, ExprError> {
    if base == 0.0 && exp < 0.0 {
        return Err(ExprError::DivisionByZero);
    }

    if base == 0.0 && exp == 0.0 {
        return Ok(1.0);
    }

    if base < 0.0 {
        if Float::fract(exp) != 0.0 {
            return Err(ExprError::DomainError(
                "negative base with non-integer exponent",
            ));
        }

        if exp >= f64::from(i32::MIN) && exp <= f64::from(i32::MAX) {
            return Ok(Elementary::powi(base, exp as i32));
        }

        return Err(ExprError::NonFiniteValue);
    }

    Ok(Elementary::powf(base, exp))
}

fn has_temporal_operator(formula: &StlFormula) -> bool {
    match formula {
        StlFormula::Atomic(_) => false,
        StlFormula::Not(inner) => has_temporal_operator(inner),
        StlFormula::And(a, b) | StlFormula::Or(a, b) | StlFormula::Implies(a, b) => {
            has_temporal_operator(a) || has_temporal_operator(b)
        }
        StlFormula::Always { .. } | StlFormula::Eventually { .. } | StlFormula::Until { .. } => {
            true
        }
    }
}
