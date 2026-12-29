//! SSA IR lowering, hash-consed CSE, FMA/AXPY/affine peephole fusion,
//! dead-code elimination, and linear-scan register allocation for [`CompiledExpr`].

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use thaum::parsing::Dimension;
use thaum::{Elementary, Float};

use crate::ExprError;
use crate::ast::{Expr, UnaryOp};
use crate::stl::{CompareOp, StlFormula, StlPredicate};

use super::{CompiledExpr, Instruction, Op, OutputSource, Source, eval_pow_scalar};

// ---------------------------------------------------------------------------
// SSA IR Builder with Hash-Consed CSE, Peephole FMA/Affine Fusion, DCE, and
// Linear-Scan Physical Register Allocation
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum SsaRef {
    Const(u64),
    Input(u16),
    Node(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SsaOp {
    Add(SsaRef, SsaRef),
    Sub(SsaRef, SsaRef),
    Mul(SsaRef, SsaRef),
    Div(SsaRef, SsaRef),
    Fma(SsaRef, SsaRef, SsaRef),
    Axpy(u64, SsaRef, SsaRef),
    Affine(SsaRef, u64, u64),
    AddConst(SsaRef, u64),
    SubConst(SsaRef, u64),
    ConstSub(u64, SsaRef),
    Scale(SsaRef, u64),
    DivConst(SsaRef, u64),
    ConstDiv(u64, SsaRef),
    Neg(SsaRef),
    Abs(SsaRef),
    Min(SsaRef, SsaRef),
    Max(SsaRef, SsaRef),
    Sqrt(SsaRef),
    Exp(SsaRef),
    Ln(SsaRef),
    Log10(SsaRef),
    Db20(SsaRef),
    Db10(SsaRef),
    Sin(SsaRef),
    Cos(SsaRef),
    Tan(SsaRef),
    PowInt(SsaRef, i32),
    Pow(SsaRef, SsaRef),
}

impl SsaOp {
    fn visit_refs(self, mut f: impl FnMut(SsaRef)) {
        match self {
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Min(a, b)
            | Self::Max(a, b)
            | Self::Pow(a, b)
            | Self::Axpy(_, a, b) => {
                f(a);
                f(b);
            }
            Self::Fma(a, b, c) => {
                f(a);
                f(b);
                f(c);
            }
            Self::Affine(x, _, _)
            | Self::AddConst(x, _)
            | Self::SubConst(x, _)
            | Self::ConstSub(_, x)
            | Self::Scale(x, _)
            | Self::DivConst(x, _)
            | Self::ConstDiv(_, x)
            | Self::Neg(x)
            | Self::Abs(x)
            | Self::Sqrt(x)
            | Self::Exp(x)
            | Self::Ln(x)
            | Self::Log10(x)
            | Self::Db20(x)
            | Self::Db10(x)
            | Self::Sin(x)
            | Self::Cos(x)
            | Self::Tan(x)
            | Self::PowInt(x, _) => {
                f(x);
            }
        }
    }
}

pub(super) struct IrBuilder {
    var_map: BTreeMap<String, (u16, Dimension)>,
    nodes: Vec<SsaOp>,
    cse: BTreeMap<SsaOp, SsaRef>,
}

impl IrBuilder {
    pub(super) fn new() -> Self {
        Self {
            var_map: BTreeMap::new(),
            nodes: Vec::new(),
            cse: BTreeMap::new(),
        }
    }

    fn intern_var(&mut self, name: &str, dim: Dimension) -> Result<SsaRef, ExprError> {
        if let Some(&(slot, existing_dim)) = self.var_map.get(name) {
            if existing_dim != dim {
                return Err(ExprError::DimensionMismatch {
                    op: "var",
                    lhs: existing_dim,
                    rhs: dim,
                });
            }

            return Ok(SsaRef::Input(slot));
        }

        let slot = u16::try_from(self.var_map.len())
            .map_err(|_| ExprError::InvalidVariableSet("too many variables in expression"))?;
        self.var_map.insert(String::from(name), (slot, dim));

        Ok(SsaRef::Input(slot))
    }

    fn emit(&mut self, op: SsaOp) -> Result<SsaRef, ExprError> {
        if let Some(&existing) = self.cse.get(&op) {
            return Ok(existing);
        }

        let id = u32::try_from(self.nodes.len())
            .map_err(|_| ExprError::InvalidVariableSet("expression bytecode too large"))?;
        let ssa = SsaRef::Node(id);
        self.nodes.push(op);
        self.cse.insert(op, ssa);

        Ok(ssa)
    }

    fn emit_const(value: f64) -> Result<SsaRef, ExprError> {
        if !value.is_finite() {
            return Err(ExprError::NonFiniteValue);
        }

        Ok(SsaRef::Const(value.to_bits()))
    }

    fn emit_add(&mut self, a: SsaRef, b: SsaRef) -> Result<SsaRef, ExprError> {
        match (a, b) {
            (SsaRef::Const(ca), SsaRef::Const(cb)) => {
                let sum = f64::from_bits(ca) + f64::from_bits(cb);
                Self::emit_const(sum)
            }
            (SsaRef::Const(c), x) | (x, SsaRef::Const(c)) => {
                let cv = f64::from_bits(c);
                if cv == 0.0 {
                    return Ok(x);
                }

                // Fuse `Scale(u, s) + c` into `Affine(u, s, c)`.
                if let SsaRef::Node(nid) = x
                    && let SsaOp::Scale(u, s) = self.nodes[nid as usize]
                {
                    return self.emit(SsaOp::Affine(u, s, c));
                }

                self.emit(SsaOp::AddConst(x, c))
            }
            _ => {
                // Commutative canonical ordering maximizes CSE hits.
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };

                self.emit(SsaOp::Add(lo, hi))
            }
        }
    }

    fn emit_sub(&mut self, a: SsaRef, b: SsaRef) -> Result<SsaRef, ExprError> {
        match (a, b) {
            (SsaRef::Const(ca), SsaRef::Const(cb)) => {
                let diff = f64::from_bits(ca) - f64::from_bits(cb);
                Self::emit_const(diff)
            }
            (x, SsaRef::Const(c)) => {
                let cv = f64::from_bits(c);
                if cv == 0.0 {
                    return Ok(x);
                }

                self.emit(SsaOp::SubConst(x, c))
            }
            (SsaRef::Const(c), x) => {
                let cv = f64::from_bits(c);
                if cv == 0.0 {
                    return self.emit_neg(x);
                }

                self.emit(SsaOp::ConstSub(c, x))
            }
            _ => {
                if a == b {
                    return Self::emit_const(0.0);
                }

                self.emit(SsaOp::Sub(a, b))
            }
        }
    }

    fn emit_mul(&mut self, a: SsaRef, b: SsaRef) -> Result<SsaRef, ExprError> {
        match (a, b) {
            (SsaRef::Const(ca), SsaRef::Const(cb)) => {
                let prod = f64::from_bits(ca) * f64::from_bits(cb);
                Self::emit_const(prod)
            }
            (SsaRef::Const(c), x) | (x, SsaRef::Const(c)) => {
                let cv = f64::from_bits(c);
                if cv == 1.0 {
                    return Ok(x);
                }
                if cv == -1.0 {
                    return self.emit_neg(x);
                }

                self.emit(SsaOp::Scale(x, c))
            }
            _ => {
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };

                self.emit(SsaOp::Mul(lo, hi))
            }
        }
    }

    fn emit_div(&mut self, a: SsaRef, b: SsaRef) -> Result<SsaRef, ExprError> {
        match (a, b) {
            (SsaRef::Const(ca), SsaRef::Const(cb)) => {
                let bv = f64::from_bits(cb);
                if bv == 0.0 {
                    return self.emit(SsaOp::DivConst(a, cb));
                }

                Self::emit_const(f64::from_bits(ca) / bv)
            }
            (x, SsaRef::Const(c)) => {
                let cv = f64::from_bits(c);
                if cv == 1.0 {
                    return Ok(x);
                }
                if cv == -1.0 {
                    return self.emit_neg(x);
                }

                self.emit(SsaOp::DivConst(x, c))
            }
            (SsaRef::Const(c), x) => self.emit(SsaOp::ConstDiv(c, x)),
            _ => self.emit(SsaOp::Div(a, b)),
        }
    }

    fn emit_neg(&mut self, x: SsaRef) -> Result<SsaRef, ExprError> {
        match x {
            SsaRef::Const(c) => Self::emit_const(-f64::from_bits(c)),
            SsaRef::Node(nid) => {
                if let SsaOp::Neg(inner) = self.nodes[nid as usize] {
                    return Ok(inner);
                }

                self.emit(SsaOp::Neg(x))
            }
            SsaRef::Input(_) => self.emit(SsaOp::Neg(x)),
        }
    }

    fn emit_min(&mut self, a: SsaRef, b: SsaRef) -> Result<SsaRef, ExprError> {
        if a == b {
            return Ok(a);
        }

        if let (SsaRef::Const(ca), SsaRef::Const(cb)) = (a, b) {
            return Self::emit_const(Float::min(f64::from_bits(ca), f64::from_bits(cb)));
        }

        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };

        self.emit(SsaOp::Min(lo, hi))
    }

    fn emit_max(&mut self, a: SsaRef, b: SsaRef) -> Result<SsaRef, ExprError> {
        if a == b {
            return Ok(a);
        }

        if let (SsaRef::Const(ca), SsaRef::Const(cb)) = (a, b) {
            return Self::emit_const(Float::max(f64::from_bits(ca), f64::from_bits(cb)));
        }

        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };

        self.emit(SsaOp::Max(lo, hi))
    }

    pub(super) fn lower_expr(
        &mut self,
        expr: &Expr,
        env: &crate::ast::DimEnv,
    ) -> Result<SsaRef, ExprError> {
        match expr {
            Expr::Const(q) => Self::emit_const(q.si()),
            Expr::Var(name) => {
                let dim = env
                    .get(name)
                    .ok_or_else(|| ExprError::UnknownVariable(name.clone()))?;

                self.intern_var(name, dim)
            }
            Expr::Neg(inner) => {
                let x = self.lower_expr(inner, env)?;
                self.emit_neg(x)
            }
            Expr::Add(lhs, rhs) => {
                let a = self.lower_expr(lhs, env)?;
                let b = self.lower_expr(rhs, env)?;
                self.emit_add(a, b)
            }
            Expr::Sub(lhs, rhs) => {
                let a = self.lower_expr(lhs, env)?;
                let b = self.lower_expr(rhs, env)?;
                self.emit_sub(a, b)
            }
            Expr::Mul(lhs, rhs) => {
                let a = self.lower_expr(lhs, env)?;
                let b = self.lower_expr(rhs, env)?;
                self.emit_mul(a, b)
            }
            Expr::Div(lhs, rhs) => {
                let a = self.lower_expr(lhs, env)?;
                let b = self.lower_expr(rhs, env)?;
                self.emit_div(a, b)
            }
            Expr::PowInt(base, k) => {
                let x = self.lower_expr(base, env)?;
                let k = *k;

                if let SsaRef::Const(c) = x {
                    let v = f64::from_bits(c);
                    if !(v == 0.0 && k < 0) {
                        let p = Elementary::powi(v, k);
                        if p.is_finite() {
                            return Self::emit_const(p);
                        }
                    }
                }

                match k {
                    0 => Self::emit_const(1.0),
                    1 => Ok(x),
                    2 => self.emit_mul(x, x),
                    3 => {
                        let sq = self.emit_mul(x, x)?;
                        self.emit_mul(sq, x)
                    }
                    4 => {
                        let sq = self.emit_mul(x, x)?;
                        self.emit_mul(sq, sq)
                    }
                    -1 => self.emit_div(SsaRef::Const(1.0_f64.to_bits()), x),
                    -2 => {
                        let sq = self.emit_mul(x, x)?;
                        self.emit_div(SsaRef::Const(1.0_f64.to_bits()), sq)
                    }
                    _ => self.emit(SsaOp::PowInt(x, k)),
                }
            }
            Expr::Pow(base, exp) => {
                let a = self.lower_expr(base, env)?;
                let b = self.lower_expr(exp, env)?;

                if let (SsaRef::Const(ca), SsaRef::Const(cb)) = (a, b)
                    && let Ok(val) = eval_pow_scalar(f64::from_bits(ca), f64::from_bits(cb))
                    && val.is_finite()
                {
                    return Self::emit_const(val);
                }

                self.emit(SsaOp::Pow(a, b))
            }
            Expr::Unary(op, inner) => {
                let x = self.lower_expr(inner, env)?;
                let ssa_op = match op {
                    UnaryOp::Sin => SsaOp::Sin(x),
                    UnaryOp::Cos => SsaOp::Cos(x),
                    UnaryOp::Tan => SsaOp::Tan(x),
                    UnaryOp::Exp => SsaOp::Exp(x),
                    UnaryOp::Ln => SsaOp::Ln(x),
                    UnaryOp::Log10 => SsaOp::Log10(x),
                    UnaryOp::Abs => SsaOp::Abs(x),
                    UnaryOp::Db20 => SsaOp::Db20(x),
                    UnaryOp::Db10 => SsaOp::Db10(x),
                    UnaryOp::Sqrt => SsaOp::Sqrt(x),
                };

                self.emit(ssa_op)
            }
        }
    }

    pub(super) fn lower_predicate(&mut self, pred: &StlPredicate) -> Result<SsaRef, ExprError> {
        let lhs_simp = pred.lhs().simplify();
        let rhs_simp = pred.rhs().simplify();
        let a = self.lower_expr(lhs_simp.expr(), lhs_simp.env())?;
        let b = self.lower_expr(rhs_simp.expr(), rhs_simp.env())?;

        match pred.op() {
            CompareOp::Ge | CompareOp::Gt => self.emit_sub(a, b),
            CompareOp::Le | CompareOp::Lt => self.emit_sub(b, a),
        }
    }

    pub(super) fn lower_state_formula(
        &mut self,
        formula: &StlFormula,
    ) -> Result<SsaRef, ExprError> {
        match formula {
            StlFormula::Atomic(pred) => self.lower_predicate(pred),
            StlFormula::Not(inner) => {
                let x = self.lower_state_formula(inner)?;
                self.emit_neg(x)
            }
            StlFormula::And(lhs, rhs) => {
                let a = self.lower_state_formula(lhs)?;
                let b = self.lower_state_formula(rhs)?;
                self.emit_min(a, b)
            }
            StlFormula::Or(lhs, rhs) => {
                let a = self.lower_state_formula(lhs)?;
                let b = self.lower_state_formula(rhs)?;
                self.emit_max(a, b)
            }
            StlFormula::Implies(lhs, rhs) => {
                let a = self.lower_state_formula(lhs)?;
                let not_a = self.emit_neg(a)?;
                let b = self.lower_state_formula(rhs)?;
                self.emit_max(not_a, b)
            }
            StlFormula::Always { .. }
            | StlFormula::Eventually { .. }
            | StlFormula::Until { .. } => Err(ExprError::InvalidVariableSet(
                "temporal formula cannot be lowered as a state-only expression",
            )),
        }
    }

    /// Run peephole FMA/AXPY fusion, dead-code elimination, deterministic sorted
    /// slot remapping, and linear-scan register allocation.
    pub(super) fn finalize(
        mut self,
        root: SsaRef,
        dimension: Dimension,
    ) -> Result<CompiledExpr, ExprError> {
        // 1. Remap input slots to deterministic sorted variable name order.
        let mut var_names = Vec::with_capacity(self.var_map.len());
        let mut var_dims = Vec::with_capacity(self.var_map.len());
        let mut slot_remap = vec![0_u16; self.var_map.len()];

        for (new_slot, (name, (old_slot, dim))) in self.var_map.into_iter().enumerate() {
            var_names.push(name);
            var_dims.push(dim);
            slot_remap[usize::from(old_slot)] = new_slot as u16;
        }

        let remap_ref = |r: SsaRef| -> SsaRef {
            match r {
                SsaRef::Input(old) => SsaRef::Input(slot_remap[usize::from(old)]),
                other => other,
            }
        };

        for node in &mut self.nodes {
            *node = remap_ssa_op(*node, remap_ref);
        }
        let root = remap_ref(root);

        // Fast paths when root requires zero instructions.
        match root {
            SsaRef::Const(bits) => {
                return Ok(CompiledExpr {
                    var_names: Vec::new(),
                    var_dims: Vec::new(),
                    dimension,
                    instructions: Vec::new(),
                    output: OutputSource::Const(f64::from_bits(bits)),
                    num_regs: 0,
                    needs_trig_scratch: false,
                });
            }
            SsaRef::Input(slot) => {
                return Ok(CompiledExpr {
                    var_names,
                    var_dims,
                    dimension,
                    instructions: Vec::new(),
                    output: OutputSource::Input(slot),
                    num_regs: 0,
                    needs_trig_scratch: false,
                });
            }
            SsaRef::Node(_) => {}
        }

        // 2. Peephole fusion of `Add(Mul(a, b), c)` -> `Fma(a, b, c)` and
        //    `Add(Scale(x, k), y)` -> `Axpy(k, x, y)` when the product has a single use.
        let use_counts = compute_use_counts(&self.nodes, root);

        for i in 0..self.nodes.len() {
            if let SsaOp::Add(lhs, rhs) = self.nodes[i] {
                if let Some(fused) = try_fuse_add(&self.nodes, &use_counts, lhs, rhs) {
                    self.nodes[i] = fused;
                } else if let Some(fused) = try_fuse_add(&self.nodes, &use_counts, rhs, lhs) {
                    self.nodes[i] = fused;
                }
            }
        }

        // 3. Dead-code elimination (mark reachable nodes from `root`).
        let mut live = vec![false; self.nodes.len()];
        if let SsaRef::Node(root_id) = root {
            live[root_id as usize] = true;
        }

        for i in (0..self.nodes.len()).rev() {
            if !live[i] {
                continue;
            }

            self.nodes[i].visit_refs(|r| {
                if let SsaRef::Node(child) = r {
                    live[child as usize] = true;
                }
            });
        }

        // Compact live nodes and collect only referenced input slots.
        let mut compact_ops: Vec<SsaOp> = Vec::new();
        let mut node_remap = vec![u32::MAX; self.nodes.len()];
        let mut input_used = vec![false; var_names.len()];

        for (old_id, &op) in self.nodes.iter().enumerate() {
            if !live[old_id] {
                continue;
            }

            let remapped = remap_ssa_op(op, |r| match r {
                SsaRef::Node(child) => SsaRef::Node(node_remap[child as usize]),
                SsaRef::Input(slot) => {
                    input_used[usize::from(slot)] = true;
                    SsaRef::Input(slot)
                }
                SsaRef::Const(bits) => SsaRef::Const(bits),
            });

            node_remap[old_id] = compact_ops.len() as u32;
            compact_ops.push(remapped);
        }

        // Prune any input slots that became dead after folding/DCE.
        let mut final_names = Vec::new();
        let mut final_dims = Vec::new();
        let mut live_slot_remap = vec![0_u16; var_names.len()];

        for (old_slot, (name, dim)) in var_names.into_iter().zip(var_dims).enumerate() {
            if input_used[old_slot] {
                live_slot_remap[old_slot] = final_names.len() as u16;
                final_names.push(name);
                final_dims.push(dim);
            }
        }

        for op in &mut compact_ops {
            *op = remap_ssa_op(*op, |r| match r {
                SsaRef::Input(slot) => SsaRef::Input(live_slot_remap[usize::from(slot)]),
                other => other,
            });
        }

        // 4. Materialize any inline constants that appear inside multi-operand ops
        //    (`Fma`, `Min`, `Max`, `Pow`, `DivConst(Const, 0)`), into explicit `LoadConst` nodes.
        let (materialized_ops, const_map) = materialize_needed_constants(&compact_ops);

        // 5. Linear-scan physical register allocation ensuring `dst` NEVER aliases
        //    any operand of the same instruction (preserving disjoint safe slice borrows).
        let total = materialized_ops.len();
        let mut last_use = vec![0usize; total];

        for (pc, op) in materialized_ops.iter().enumerate() {
            op.visit_node_operands(|child| {
                last_use[child] = pc;
            });
        }

        let mut phys_of = vec![0_u16; total];
        let mut free_regs: Vec<u16> = Vec::new();
        let mut num_regs: usize = 0;
        let mut needs_trig_scratch = false;

        for (pc, op) in materialized_ops.iter().enumerate() {
            if op.needs_trig_scratch() {
                needs_trig_scratch = true;
            }

            // Collect operand physical registers for this instruction so `dst` never aliases them.
            let mut operand_regs = [u16::MAX; 3];
            let mut op_count = 0usize;
            op.visit_node_operands(|child| {
                operand_regs[op_count] = phys_of[child];
                op_count += 1;
            });

            // Allocate a destination register distinct from all current operand registers.
            let dst_reg = if let Some(pos) = free_regs
                .iter()
                .position(|r| !operand_regs[..op_count].contains(r))
            {
                free_regs.swap_remove(pos)
            } else {
                let reg = u16::try_from(num_regs).map_err(|_| {
                    ExprError::InvalidVariableSet("expression requires too many registers")
                })?;
                num_regs += 1;
                reg
            };

            phys_of[pc] = dst_reg;

            // Free any operand registers whose liveness ends at this instruction.
            op.visit_node_operands(|child| {
                if last_use[child] == pc {
                    let freed = phys_of[child];
                    if !free_regs.contains(&freed) {
                        free_regs.push(freed);
                    }
                }
            });
        }

        // The final instruction writes straight to `out`, so its register isn't even read back.
        let mut instructions = Vec::with_capacity(total);
        for (pc, mat_op) in materialized_ops.into_iter().enumerate() {
            let op = mat_op.into_vm_op(&phys_of);
            instructions.push(Instruction {
                dst: phys_of[pc],
                op,
            });
        }

        let _ = const_map;
        let final_reg = phys_of[total - 1];

        Ok(CompiledExpr {
            var_names: final_names,
            var_dims: final_dims,
            dimension,
            instructions,
            output: OutputSource::Reg(final_reg),
            num_regs,
            needs_trig_scratch,
        })
    }
}

fn compute_use_counts(nodes: &[SsaOp], root: SsaRef) -> Vec<u32> {
    let mut counts = vec![0_u32; nodes.len()];

    if let SsaRef::Node(id) = root {
        counts[id as usize] += 1;
    }

    for &op in nodes {
        op.visit_refs(|r| {
            if let SsaRef::Node(id) = r {
                counts[id as usize] += 1;
            }
        });
    }

    counts
}

fn try_fuse_add(nodes: &[SsaOp], uses: &[u32], prod_side: SsaRef, other: SsaRef) -> Option<SsaOp> {
    let SsaRef::Node(pid) = prod_side else {
        return None;
    };

    if uses[pid as usize] != 1 {
        return None;
    }

    match nodes[pid as usize] {
        SsaOp::Mul(a, b) => Some(SsaOp::Fma(a, b, other)),
        SsaOp::Scale(x, k) => Some(SsaOp::Axpy(k, x, other)),
        _ => None,
    }
}

fn remap_ssa_op(op: SsaOp, mut f: impl FnMut(SsaRef) -> SsaRef) -> SsaOp {
    match op {
        SsaOp::Add(a, b) => SsaOp::Add(f(a), f(b)),
        SsaOp::Sub(a, b) => SsaOp::Sub(f(a), f(b)),
        SsaOp::Mul(a, b) => SsaOp::Mul(f(a), f(b)),
        SsaOp::Div(a, b) => SsaOp::Div(f(a), f(b)),
        SsaOp::Fma(a, b, c) => SsaOp::Fma(f(a), f(b), f(c)),
        SsaOp::Axpy(k, x, y) => SsaOp::Axpy(k, f(x), f(y)),
        SsaOp::Affine(x, s, o) => SsaOp::Affine(f(x), s, o),
        SsaOp::AddConst(x, c) => SsaOp::AddConst(f(x), c),
        SsaOp::SubConst(x, c) => SsaOp::SubConst(f(x), c),
        SsaOp::ConstSub(c, x) => SsaOp::ConstSub(c, f(x)),
        SsaOp::Scale(x, c) => SsaOp::Scale(f(x), c),
        SsaOp::DivConst(x, c) => SsaOp::DivConst(f(x), c),
        SsaOp::ConstDiv(c, x) => SsaOp::ConstDiv(c, f(x)),
        SsaOp::Neg(x) => SsaOp::Neg(f(x)),
        SsaOp::Abs(x) => SsaOp::Abs(f(x)),
        SsaOp::Min(a, b) => SsaOp::Min(f(a), f(b)),
        SsaOp::Max(a, b) => SsaOp::Max(f(a), f(b)),
        SsaOp::Sqrt(x) => SsaOp::Sqrt(f(x)),
        SsaOp::Exp(x) => SsaOp::Exp(f(x)),
        SsaOp::Ln(x) => SsaOp::Ln(f(x)),
        SsaOp::Log10(x) => SsaOp::Log10(f(x)),
        SsaOp::Db20(x) => SsaOp::Db20(f(x)),
        SsaOp::Db10(x) => SsaOp::Db10(f(x)),
        SsaOp::Sin(x) => SsaOp::Sin(f(x)),
        SsaOp::Cos(x) => SsaOp::Cos(f(x)),
        SsaOp::Tan(x) => SsaOp::Tan(f(x)),
        SsaOp::PowInt(x, k) => SsaOp::PowInt(f(x), k),
        SsaOp::Pow(a, b) => SsaOp::Pow(f(a), f(b)),
    }
}

#[derive(Clone, Copy)]
enum MatSrc {
    Input(u16),
    Node(usize),
}

#[derive(Clone, Copy)]
enum MatOp {
    LoadConst(f64),
    Add(MatSrc, MatSrc),
    Sub(MatSrc, MatSrc),
    Mul(MatSrc, MatSrc),
    Div(MatSrc, MatSrc),
    Fma(MatSrc, MatSrc, MatSrc),
    Axpy(f64, MatSrc, MatSrc),
    Affine(MatSrc, f64, f64),
    AddConst(MatSrc, f64),
    SubConst(MatSrc, f64),
    ConstSub(f64, MatSrc),
    Scale(MatSrc, f64),
    DivConst(MatSrc, f64),
    ConstDiv(f64, MatSrc),
    Neg(MatSrc),
    Abs(MatSrc),
    Min(MatSrc, MatSrc),
    Max(MatSrc, MatSrc),
    Sqrt(MatSrc),
    Exp(MatSrc),
    Ln(MatSrc),
    Log10(MatSrc),
    Db20(MatSrc),
    Db10(MatSrc),
    Sin(MatSrc),
    Cos(MatSrc),
    Tan(MatSrc),
    PowInt(MatSrc, i32),
    Pow(MatSrc, MatSrc),
}

impl MatOp {
    fn visit_node_operands(self, mut f: impl FnMut(usize)) {
        let mut hit = |s: MatSrc| {
            if let MatSrc::Node(id) = s {
                f(id);
            }
        };

        match self {
            Self::LoadConst(_) => {}
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Axpy(_, a, b)
            | Self::Min(a, b)
            | Self::Max(a, b)
            | Self::Pow(a, b) => {
                hit(a);
                hit(b);
            }
            Self::Fma(a, b, c) => {
                hit(a);
                hit(b);
                hit(c);
            }
            Self::Affine(x, _, _)
            | Self::AddConst(x, _)
            | Self::SubConst(x, _)
            | Self::ConstSub(_, x)
            | Self::Scale(x, _)
            | Self::DivConst(x, _)
            | Self::ConstDiv(_, x)
            | Self::Neg(x)
            | Self::Abs(x)
            | Self::Sqrt(x)
            | Self::Exp(x)
            | Self::Ln(x)
            | Self::Log10(x)
            | Self::Db20(x)
            | Self::Db10(x)
            | Self::Sin(x)
            | Self::Cos(x)
            | Self::Tan(x)
            | Self::PowInt(x, _) => {
                hit(x);
            }
        }
    }

    const fn needs_trig_scratch(self) -> bool {
        matches!(self, Self::Sin(_) | Self::Cos(_))
    }

    fn into_vm_op(self, phys_of: &[u16]) -> Op {
        let cvt = |s: MatSrc| match s {
            MatSrc::Input(slot) => Source::Input(slot),
            MatSrc::Node(id) => Source::Reg(phys_of[id]),
        };

        match self {
            Self::LoadConst(c) => Op::LoadConst(c),
            Self::Add(a, b) => Op::Add(cvt(a), cvt(b)),
            Self::Sub(a, b) => Op::Sub(cvt(a), cvt(b)),
            Self::Mul(a, b) => Op::Mul(cvt(a), cvt(b)),
            Self::Div(a, b) => Op::Div(cvt(a), cvt(b)),
            Self::Fma(a, b, c) => Op::Fma(cvt(a), cvt(b), cvt(c)),
            Self::Axpy(k, x, y) => Op::Axpy(k, cvt(x), cvt(y)),
            Self::Affine(x, s, o) => Op::Affine(cvt(x), s, o),
            Self::AddConst(x, c) => Op::AddConst(cvt(x), c),
            Self::SubConst(x, c) => Op::SubConst(cvt(x), c),
            Self::ConstSub(c, x) => Op::ConstSub(c, cvt(x)),
            Self::Scale(x, c) => Op::Scale(cvt(x), c),
            Self::DivConst(x, c) => Op::DivConst(cvt(x), c),
            Self::ConstDiv(c, x) => Op::ConstDiv(c, cvt(x)),
            Self::Neg(x) => Op::Neg(cvt(x)),
            Self::Abs(x) => Op::Abs(cvt(x)),
            Self::Min(a, b) => Op::Min(cvt(a), cvt(b)),
            Self::Max(a, b) => Op::Max(cvt(a), cvt(b)),
            Self::Sqrt(x) => Op::Sqrt(cvt(x)),
            Self::Exp(x) => Op::Exp(cvt(x)),
            Self::Ln(x) => Op::Ln(cvt(x)),
            Self::Log10(x) => Op::Log10(cvt(x)),
            Self::Db20(x) => Op::Db20(cvt(x)),
            Self::Db10(x) => Op::Db10(cvt(x)),
            Self::Sin(x) => Op::Sin(cvt(x)),
            Self::Cos(x) => Op::Cos(cvt(x)),
            Self::Tan(x) => Op::Tan(cvt(x)),
            Self::PowInt(x, k) => Op::PowInt(cvt(x), k),
            Self::Pow(a, b) => Op::Pow(cvt(a), cvt(b)),
        }
    }
}

fn resolve_mat_src(
    r: SsaRef,
    old_to_new: &[usize],
    const_nodes: &mut BTreeMap<u64, usize>,
    out: &mut Vec<MatOp>,
) -> MatSrc {
    match r {
        SsaRef::Input(slot) => MatSrc::Input(slot),
        SsaRef::Node(id) => MatSrc::Node(old_to_new[id as usize]),
        SsaRef::Const(bits) => {
            if let Some(&idx) = const_nodes.get(&bits) {
                return MatSrc::Node(idx);
            }

            let idx = out.len();
            out.push(MatOp::LoadConst(f64::from_bits(bits)));
            const_nodes.insert(bits, idx);

            MatSrc::Node(idx)
        }
    }
}

fn materialize_needed_constants(compact_ops: &[SsaOp]) -> (Vec<MatOp>, BTreeMap<u64, usize>) {
    let mut out = Vec::with_capacity(compact_ops.len());
    let mut const_nodes: BTreeMap<u64, usize> = BTreeMap::new();
    let mut old_to_new = vec![0usize; compact_ops.len()];

    for (old_id, &op) in compact_ops.iter().enumerate() {
        let mat_op = match op {
            SsaOp::Add(a, b) => {
                let ma = resolve_mat_src(a, &old_to_new, &mut const_nodes, &mut out);
                let mb = resolve_mat_src(b, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Add(ma, mb)
            }
            SsaOp::Sub(a, b) => {
                let ma = resolve_mat_src(a, &old_to_new, &mut const_nodes, &mut out);
                let mb = resolve_mat_src(b, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Sub(ma, mb)
            }
            SsaOp::Mul(a, b) => {
                let ma = resolve_mat_src(a, &old_to_new, &mut const_nodes, &mut out);
                let mb = resolve_mat_src(b, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Mul(ma, mb)
            }
            SsaOp::Div(a, b) => {
                let ma = resolve_mat_src(a, &old_to_new, &mut const_nodes, &mut out);
                let mb = resolve_mat_src(b, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Div(ma, mb)
            }
            SsaOp::Fma(a, b, c) => {
                let ma = resolve_mat_src(a, &old_to_new, &mut const_nodes, &mut out);
                let mb = resolve_mat_src(b, &old_to_new, &mut const_nodes, &mut out);
                let mc = resolve_mat_src(c, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Fma(ma, mb, mc)
            }
            SsaOp::Axpy(k, x, y) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                let my = resolve_mat_src(y, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Axpy(f64::from_bits(k), mx, my)
            }
            SsaOp::Affine(x, s, o) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Affine(mx, f64::from_bits(s), f64::from_bits(o))
            }
            SsaOp::AddConst(x, c) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::AddConst(mx, f64::from_bits(c))
            }
            SsaOp::SubConst(x, c) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::SubConst(mx, f64::from_bits(c))
            }
            SsaOp::ConstSub(c, x) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::ConstSub(f64::from_bits(c), mx)
            }
            SsaOp::Scale(x, c) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Scale(mx, f64::from_bits(c))
            }
            SsaOp::DivConst(x, c) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::DivConst(mx, f64::from_bits(c))
            }
            SsaOp::ConstDiv(c, x) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::ConstDiv(f64::from_bits(c), mx)
            }
            SsaOp::Neg(x) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Neg(mx)
            }
            SsaOp::Abs(x) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Abs(mx)
            }
            SsaOp::Min(a, b) => {
                let ma = resolve_mat_src(a, &old_to_new, &mut const_nodes, &mut out);
                let mb = resolve_mat_src(b, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Min(ma, mb)
            }
            SsaOp::Max(a, b) => {
                let ma = resolve_mat_src(a, &old_to_new, &mut const_nodes, &mut out);
                let mb = resolve_mat_src(b, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Max(ma, mb)
            }
            SsaOp::Sqrt(x) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Sqrt(mx)
            }
            SsaOp::Exp(x) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Exp(mx)
            }
            SsaOp::Ln(x) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Ln(mx)
            }
            SsaOp::Log10(x) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Log10(mx)
            }
            SsaOp::Db20(x) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Db20(mx)
            }
            SsaOp::Db10(x) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Db10(mx)
            }
            SsaOp::Sin(x) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Sin(mx)
            }
            SsaOp::Cos(x) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Cos(mx)
            }
            SsaOp::Tan(x) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Tan(mx)
            }
            SsaOp::PowInt(x, k) => {
                let mx = resolve_mat_src(x, &old_to_new, &mut const_nodes, &mut out);
                MatOp::PowInt(mx, k)
            }
            SsaOp::Pow(a, b) => {
                let ma = resolve_mat_src(a, &old_to_new, &mut const_nodes, &mut out);
                let mb = resolve_mat_src(b, &old_to_new, &mut const_nodes, &mut out);
                MatOp::Pow(ma, mb)
            }
        };

        old_to_new[old_id] = out.len();
        out.push(mat_op);
    }

    (out, const_nodes)
}
