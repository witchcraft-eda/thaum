//! Dimensional expression AST, type inference, algebraic simplification,
//! symbolic differentiation, and SI evaluation.

use alloc::borrow::ToOwned;
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use core::fmt;

use thaum::parsing::Dimension;
use thaum::{DynQuantity, Elementary, Float, Magnitude};

use crate::parser::parse_expr;
use crate::{ExprError, dim_div, dim_mul, dim_pow, dim_sqrt};

/// Unary mathematical function supported by [`Expr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum UnaryOp {
    /// Sine of a dimensionless angle in radians (`sin(x)`).
    Sin,
    /// Cosine of a dimensionless angle in radians (`cos(x)`).
    Cos,
    /// Tangent of a dimensionless angle in radians (`tan(x)`).
    Tan,
    /// Natural exponential (`exp(x)`).
    Exp,
    /// Natural logarithm (`ln(x)`).
    Ln,
    /// Base-10 logarithm (`log10(x)`).
    Log10,
    /// Absolute value preserving the physical dimension (`abs(x)`).
    Abs,
    /// Amplitude decibel conversion `20 * log10(x)` (`db20(x)`).
    Db20,
    /// Power decibel conversion `10 * log10(x)` (`db10(x)`).
    Db10,
    /// Principal square root halving every base-dimension exponent (`sqrt(x)`).
    Sqrt,
}

impl UnaryOp {
    /// Canonical function identifier as written in expression source code.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::Exp => "exp",
            Self::Ln => "ln",
            Self::Log10 => "log10",
            Self::Abs => "abs",
            Self::Db20 => "db20",
            Self::Db10 => "db10",
            Self::Sqrt => "sqrt",
        }
    }
}

impl fmt::Display for UnaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Abstract syntax tree for physical expressions.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Expr {
    /// Constant physical quantity (including dimensionless scalars).
    Const(DynQuantity),
    /// Named variable resolved against a [`DimEnv`].
    Var(String),
    /// Arithmetic negation (`-x`).
    Neg(Box<Expr>),
    /// Addition (`lhs + rhs`).
    Add(Box<Expr>, Box<Expr>),
    /// Subtraction (`lhs - rhs`).
    Sub(Box<Expr>, Box<Expr>),
    /// Multiplication (`lhs * rhs`).
    Mul(Box<Expr>, Box<Expr>),
    /// Division (`lhs / rhs`).
    Div(Box<Expr>, Box<Expr>),
    /// Integer power (`base^k`), scaling physical dimension exponents by `k`.
    PowInt(Box<Expr>, i32),
    /// General power (`base^exp`).
    Pow(Box<Expr>, Box<Expr>),
    /// Unary function call (`op(arg)`).
    Unary(UnaryOp, Box<Expr>),
}

/// Mapping from symbolic variable names to their declared physical [`Dimension`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DimEnv {
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_dim::dim_map"))]
    bindings: BTreeMap<String, Dimension>,
}

impl DimEnv {
    /// Create an empty dimension environment.
    #[must_use]
    pub fn new() -> Self {
        Self {
            bindings: BTreeMap::new(),
        }
    }

    /// Builder-style helper that inserts `name -> dim` and returns the updated environment.
    #[must_use]
    pub fn bind(mut self, name: impl Into<String>, dim: Dimension) -> Self {
        self.bindings.insert(name.into(), dim);

        self
    }

    /// Insert or overwrite a variable dimension binding.
    pub fn insert(&mut self, name: impl Into<String>, dim: Dimension) {
        self.bindings.insert(name.into(), dim);
    }

    /// Look up the declared [`Dimension`] of `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<Dimension> {
        self.bindings.get(name).copied()
    }

    /// Return whether `name` is bound in this environment.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.bindings.contains_key(name)
    }

    /// Number of bound variables in this environment.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bindings.len()
    }

    /// Return whether this environment has no bindings.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bindings.is_empty()
    }

    /// Iterate over `(name, dimension)` bindings in deterministic key order.
    pub fn iter(&self) -> alloc::collections::btree_map::Iter<'_, String, Dimension> {
        self.bindings.iter()
    }
}

/// Dimension-checked expression paired with its inferred [`Dimension`] and [`DimEnv`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TypedExpr {
    expr: Expr,
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_dim::dim"))]
    dimension: Dimension,
    env: DimEnv,
}

impl TypedExpr {
    /// Parse `source` and perform strict compile-time dimensional type inference against `env`.
    ///
    /// Standalone identifiers are looked up in `env` first; if absent, `pi` and
    /// `e` resolve to dimensionless mathematical constants.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::Parse`] on syntax or literal errors,
    /// [`ExprError::UnknownVariable`] for unbound variables,
    /// [`ExprError::DimensionMismatch`] for incompatible `+`/`-` operands,
    /// [`ExprError::NonDimensionlessArgument`] for dimensioned arguments to
    /// transcendental/logarithmic functions or non-integer powers,
    /// [`ExprError::FractionalDimensionExponent`] for `sqrt` on odd exponents,
    /// [`ExprError::DimensionOverflow`] on `i16` exponent overflow, or
    /// [`ExprError::NonFiniteValue`] for non-finite constants.
    pub fn compile(source: &str, env: &DimEnv) -> Result<Self, ExprError> {
        let raw = parse_expr(source)?;

        Self::from_expr(raw, env)
    }

    /// Type-check and normalize a pre-built [`Expr`] AST against `env`.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError`] if any variable is unbound, any dimension rule is
    /// violated, a constant is non-finite, or dimension arithmetic overflows.
    pub fn from_expr(expr: Expr, env: &DimEnv) -> Result<Self, ExprError> {
        let (typed_expr, dimension) = infer_dimension(expr, env)?;

        Ok(Self {
            expr: typed_expr,
            dimension,
            env: env.clone(),
        })
    }

    /// Borrow the validated [`Expr`] AST.
    #[must_use]
    pub const fn expr(&self) -> &Expr {
        &self.expr
    }

    /// Return the inferred physical [`Dimension`] of this expression.
    #[must_use]
    pub const fn dimension(&self) -> Dimension {
        self.dimension
    }

    /// Borrow the [`DimEnv`] associated with this expression.
    #[must_use]
    pub const fn env(&self) -> &DimEnv {
        &self.env
    }

    /// Perform dimension-preserving constant folding and algebraic identity elimination.
    #[must_use]
    pub fn simplify(&self) -> Self {
        let (simplified, dim) = simplify_node(&self.expr, &self.env);

        Self {
            expr: simplified,
            dimension: dim,
            env: self.env.clone(),
        }
    }

    /// Compute the exact symbolic partial derivative `∂self / ∂var`, simplified algebraically.
    ///
    /// The resulting expression carries physical dimension `self.dimension() / env[var]`.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::UnknownVariable`] if `var` is not bound in `self.env()`,
    /// or [`ExprError::DimensionOverflow`] if computing the derivative dimension
    /// overflows `i16`.
    pub fn differentiate(&self, var: &str) -> Result<Self, ExprError> {
        let var_dim = self
            .env
            .get(var)
            .ok_or_else(|| ExprError::UnknownVariable(var.to_owned()))?;

        let out_dim = dim_div(self.dimension, var_dim)?;
        let (raw_deriv, _) = diff_node(&self.expr, var, var_dim, &self.env)?;

        let deriv = Self {
            expr: raw_deriv,
            dimension: out_dim,
            env: self.env.clone(),
        };

        Ok(deriv.simplify())
    }

    /// Evaluate this expression in coherent SI using the supplied variable values.
    ///
    /// Every variable referenced by the expression must be present in `values`,
    /// carry a finite SI scalar, and match the [`Dimension`] declared in `self.env()`.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::UnknownVariable`] if a referenced variable is missing,
    /// [`ExprError::DimensionMismatch`] if a provided quantity has the wrong dimension,
    /// [`ExprError::DivisionByZero`] on division by zero or negative power of zero,
    /// [`ExprError::DomainError`] if an elementary function receives an out-of-domain input,
    /// or [`ExprError::NonFiniteValue`] if any input or intermediate result is non-finite.
    pub fn evaluate(
        &self,
        values: &BTreeMap<String, DynQuantity>,
    ) -> Result<DynQuantity, ExprError> {
        let si = eval_node(&self.expr, &self.env, values)?;

        if !si.is_finite() {
            return Err(ExprError::NonFiniteValue);
        }

        Ok(DynQuantity::from_si(si, self.dimension))
    }

    /// Compile this dimension-checked expression into a flat, CSE-folded SIMD
    /// register bytecode program ([`crate::CompiledExpr`]) for zero-allocation
    /// bulk evaluation over canonical-SI `&[f64]` slices.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError`] if bytecode compilation fails (for example, if a
    /// constant is non-finite or the expression exceeds VM register limits).
    pub fn compile_vm(&self) -> Result<crate::CompiledExpr, ExprError> {
        crate::CompiledExpr::compile(self)
    }
}

fn infer_dimension(expr: Expr, env: &DimEnv) -> Result<(Expr, Dimension), ExprError> {
    match expr {
        Expr::Const(q) => {
            if !q.is_finite() {
                return Err(ExprError::NonFiniteValue);
            }

            let dim = q.dimension();
            Ok((Expr::Const(q), dim))
        }
        Expr::Var(name) => {
            if let Some(dim) = env.get(&name) {
                return Ok((Expr::Var(name), dim));
            }

            if name == "pi" {
                return Ok((
                    Expr::Const(DynQuantity::from_si(f64::PI, Dimension::DIMENSIONLESS)),
                    Dimension::DIMENSIONLESS,
                ));
            }

            if name == "e" {
                return Ok((
                    Expr::Const(DynQuantity::from_si(f64::E, Dimension::DIMENSIONLESS)),
                    Dimension::DIMENSIONLESS,
                ));
            }

            Err(ExprError::UnknownVariable(name))
        }
        Expr::Neg(inner) => {
            let (inner_expr, dim) = infer_dimension(*inner, env)?;

            Ok((Expr::Neg(Box::new(inner_expr)), dim))
        }
        Expr::Add(lhs, rhs) => {
            let (lhs_expr, lhs_dim) = infer_dimension(*lhs, env)?;
            let (rhs_expr, rhs_dim) = infer_dimension(*rhs, env)?;

            if lhs_dim != rhs_dim {
                return Err(ExprError::DimensionMismatch {
                    op: "+",
                    lhs: lhs_dim,
                    rhs: rhs_dim,
                });
            }

            Ok((Expr::Add(Box::new(lhs_expr), Box::new(rhs_expr)), lhs_dim))
        }
        Expr::Sub(lhs, rhs) => {
            let (lhs_expr, lhs_dim) = infer_dimension(*lhs, env)?;
            let (rhs_expr, rhs_dim) = infer_dimension(*rhs, env)?;

            if lhs_dim != rhs_dim {
                return Err(ExprError::DimensionMismatch {
                    op: "-",
                    lhs: lhs_dim,
                    rhs: rhs_dim,
                });
            }

            Ok((Expr::Sub(Box::new(lhs_expr), Box::new(rhs_expr)), lhs_dim))
        }
        Expr::Mul(lhs, rhs) => {
            let (lhs_expr, lhs_dim) = infer_dimension(*lhs, env)?;
            let (rhs_expr, rhs_dim) = infer_dimension(*rhs, env)?;
            let dim = dim_mul(lhs_dim, rhs_dim)?;

            Ok((Expr::Mul(Box::new(lhs_expr), Box::new(rhs_expr)), dim))
        }
        Expr::Div(lhs, rhs) => {
            let (lhs_expr, lhs_dim) = infer_dimension(*lhs, env)?;
            let (rhs_expr, rhs_dim) = infer_dimension(*rhs, env)?;
            let dim = dim_div(lhs_dim, rhs_dim)?;

            Ok((Expr::Div(Box::new(lhs_expr), Box::new(rhs_expr)), dim))
        }
        Expr::PowInt(base, k) => {
            let (base_expr, base_dim) = infer_dimension(*base, env)?;
            let dim = dim_pow(base_dim, k)?;

            Ok((Expr::PowInt(Box::new(base_expr), k), dim))
        }
        Expr::Pow(base, exp) => {
            let (base_expr, base_dim) = infer_dimension(*base, env)?;
            let (exp_expr, exp_dim) = infer_dimension(*exp, env)?;

            if exp_dim != Dimension::DIMENSIONLESS {
                return Err(ExprError::NonDimensionlessArgument {
                    func: "^",
                    actual: exp_dim,
                });
            }

            if let Some(k_f64) = try_eval_const(&exp_expr)
                && k_f64.is_finite()
                && Float::fract(k_f64) == 0.0
            {
                if k_f64 >= f64::from(i16::MIN) && k_f64 <= f64::from(i16::MAX) {
                    let k = k_f64 as i32;
                    let dim = dim_pow(base_dim, k)?;

                    return Ok((Expr::PowInt(Box::new(base_expr), k), dim));
                }

                if base_dim != Dimension::DIMENSIONLESS {
                    return Err(ExprError::DimensionOverflow);
                }
            }

            if base_dim != Dimension::DIMENSIONLESS {
                return Err(ExprError::NonDimensionlessArgument {
                    func: "^",
                    actual: base_dim,
                });
            }

            Ok((
                Expr::Pow(Box::new(base_expr), Box::new(exp_expr)),
                Dimension::DIMENSIONLESS,
            ))
        }
        Expr::Unary(op, inner) => {
            let (inner_expr, inner_dim) = infer_dimension(*inner, env)?;

            let out_dim = match op {
                UnaryOp::Sqrt => dim_sqrt(inner_dim)?,
                UnaryOp::Abs => inner_dim,
                UnaryOp::Sin
                | UnaryOp::Cos
                | UnaryOp::Tan
                | UnaryOp::Exp
                | UnaryOp::Ln
                | UnaryOp::Log10
                | UnaryOp::Db20
                | UnaryOp::Db10 => {
                    if inner_dim != Dimension::DIMENSIONLESS {
                        return Err(ExprError::NonDimensionlessArgument {
                            func: op.name(),
                            actual: inner_dim,
                        });
                    }

                    Dimension::DIMENSIONLESS
                }
            };

            Ok((Expr::Unary(op, Box::new(inner_expr)), out_dim))
        }
    }
}

fn try_eval_const(expr: &Expr) -> Option<f64> {
    let empty_env = DimEnv::new();
    let empty_vals = BTreeMap::new();

    eval_node(expr, &empty_env, &empty_vals)
        .ok()
        .filter(|v| v.is_finite())
}

fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn zero_const(dim: Dimension) -> Expr {
    Expr::Const(DynQuantity::from_si(0.0, dim))
}

fn scalar_const(val: f64) -> Expr {
    Expr::Const(DynQuantity::from_si(
        normalize_zero(val),
        Dimension::DIMENSIONLESS,
    ))
}

fn is_zero_const(expr: &Expr) -> bool {
    matches!(expr, Expr::Const(q) if q.si() == 0.0)
}

fn is_dimless_one(expr: &Expr) -> bool {
    matches!(expr, Expr::Const(q) if q.dimension() == Dimension::DIMENSIONLESS && q.si() == 1.0)
}

fn is_dimless_neg_one(expr: &Expr) -> bool {
    matches!(expr, Expr::Const(q) if q.dimension() == Dimension::DIMENSIONLESS && q.si() == -1.0)
}

fn simplify_neg(inner: Expr, dim: Dimension) -> (Expr, Dimension) {
    match inner {
        Expr::Const(q) => (
            Expr::Const(DynQuantity::from_si(normalize_zero(-q.si()), dim)),
            dim,
        ),
        Expr::Neg(x) => (*x, dim),
        other => (Expr::Neg(Box::new(other)), dim),
    }
}

fn simplify_node(expr: &Expr, env: &DimEnv) -> (Expr, Dimension) {
    match expr {
        Expr::Const(q) => (Expr::Const(q.clone()), q.dimension()),
        Expr::Var(name) => (
            Expr::Var(name.clone()),
            env.get(name).unwrap_or(Dimension::DIMENSIONLESS),
        ),
        Expr::Neg(inner) => {
            let (e, d) = simplify_node(inner, env);

            simplify_neg(e, d)
        }
        Expr::Add(a, b) => {
            let (ea, da) = simplify_node(a, env);
            let (eb, _) = simplify_node(b, env);

            if let (Expr::Const(qa), Expr::Const(qb)) = (&ea, &eb) {
                let sum = qa.si() + qb.si();
                if sum.is_finite() {
                    return (
                        Expr::Const(DynQuantity::from_si(normalize_zero(sum), da)),
                        da,
                    );
                }
            }

            if is_zero_const(&ea) {
                return (eb, da);
            }

            if is_zero_const(&eb) {
                return (ea, da);
            }

            if let Expr::Neg(inner) = &eb
                && **inner == ea
            {
                return (zero_const(da), da);
            }

            if let Expr::Neg(inner) = &ea
                && **inner == eb
            {
                return (zero_const(da), da);
            }

            (Expr::Add(Box::new(ea), Box::new(eb)), da)
        }
        Expr::Sub(a, b) => {
            let (ea, da) = simplify_node(a, env);
            let (eb, _) = simplify_node(b, env);

            if let (Expr::Const(qa), Expr::Const(qb)) = (&ea, &eb) {
                let diff = qa.si() - qb.si();
                if diff.is_finite() {
                    return (
                        Expr::Const(DynQuantity::from_si(normalize_zero(diff), da)),
                        da,
                    );
                }
            }

            if is_zero_const(&eb) {
                return (ea, da);
            }

            if is_zero_const(&ea) {
                return simplify_neg(eb, da);
            }

            if ea == eb {
                return (zero_const(da), da);
            }

            (Expr::Sub(Box::new(ea), Box::new(eb)), da)
        }
        Expr::Mul(a, b) => {
            let (ea, da) = simplify_node(a, env);
            let (eb, db) = simplify_node(b, env);
            let d = dim_mul(da, db).unwrap_or(Dimension::DIMENSIONLESS);

            if let (Expr::Const(qa), Expr::Const(qb)) = (&ea, &eb) {
                let prod = qa.si() * qb.si();
                if prod.is_finite() {
                    return (
                        Expr::Const(DynQuantity::from_si(normalize_zero(prod), d)),
                        d,
                    );
                }
            }

            if is_zero_const(&ea) || is_zero_const(&eb) {
                return (zero_const(d), d);
            }

            if is_dimless_one(&ea) {
                return (eb, d);
            }

            if is_dimless_one(&eb) {
                return (ea, d);
            }

            if is_dimless_neg_one(&ea) {
                return simplify_neg(eb, d);
            }

            if is_dimless_neg_one(&eb) {
                return simplify_neg(ea, d);
            }

            (Expr::Mul(Box::new(ea), Box::new(eb)), d)
        }
        Expr::Div(a, b) => {
            let (ea, da) = simplify_node(a, env);
            let (eb, db) = simplify_node(b, env);
            let d = dim_div(da, db).unwrap_or(Dimension::DIMENSIONLESS);

            if let (Expr::Const(qa), Expr::Const(qb)) = (&ea, &eb)
                && qb.si() != 0.0
            {
                let quot = qa.si() / qb.si();
                if quot.is_finite() {
                    return (
                        Expr::Const(DynQuantity::from_si(normalize_zero(quot), d)),
                        d,
                    );
                }
            }

            if is_dimless_one(&eb) {
                return (ea, d);
            }

            if is_dimless_neg_one(&eb) {
                return simplify_neg(ea, d);
            }

            if is_zero_const(&ea) && !is_zero_const(&eb) {
                return (zero_const(d), d);
            }

            (Expr::Div(Box::new(ea), Box::new(eb)), d)
        }
        Expr::PowInt(base, k) => {
            let (eb, db) = simplify_node(base, env);
            let k = *k;

            if k == 0 {
                return (scalar_const(1.0), Dimension::DIMENSIONLESS);
            }

            if k == 1 {
                return (eb, db);
            }

            let d = dim_pow(db, k).unwrap_or(Dimension::DIMENSIONLESS);

            if let Expr::Const(q) = &eb
                && !(q.si() == 0.0 && k < 0)
            {
                let powered = Elementary::powi(q.si(), k);
                if powered.is_finite() {
                    return (
                        Expr::Const(DynQuantity::from_si(normalize_zero(powered), d)),
                        d,
                    );
                }
            }

            (Expr::PowInt(Box::new(eb), k), d)
        }
        Expr::Pow(base, exp) => {
            let (eb, db) = simplify_node(base, env);
            let (ee, _) = simplify_node(exp, env);

            if let Expr::Const(qe) = &ee {
                let p = qe.si();

                if p.is_finite()
                    && Float::fract(p) == 0.0
                    && p >= f64::from(i16::MIN)
                    && p <= f64::from(i16::MAX)
                {
                    let k = p as i32;
                    return simplify_node(&Expr::PowInt(Box::new(eb), k), env);
                }

                if let Expr::Const(qb) = &eb
                    && let Ok(val) = eval_pow(qb.si(), p)
                    && val.is_finite()
                {
                    return (scalar_const(val), Dimension::DIMENSIONLESS);
                }
            }

            if is_dimless_one(&eb) {
                return (scalar_const(1.0), Dimension::DIMENSIONLESS);
            }

            let _ = db;
            (
                Expr::Pow(Box::new(eb), Box::new(ee)),
                Dimension::DIMENSIONLESS,
            )
        }
        Expr::Unary(op, inner) => {
            let (ei, di) = simplify_node(inner, env);
            let d = match op {
                UnaryOp::Sqrt => dim_sqrt(di).unwrap_or(Dimension::DIMENSIONLESS),
                UnaryOp::Abs => di,
                _ => Dimension::DIMENSIONLESS,
            };

            if let Expr::Const(q) = &ei
                && let Ok(val) = eval_unary(*op, q.si())
                && val.is_finite()
            {
                return (Expr::Const(DynQuantity::from_si(normalize_zero(val), d)), d);
            }

            (Expr::Unary(*op, Box::new(ei)), d)
        }
    }
}

/// Returns `(d(expr)/d(var), dim(expr))`.
fn diff_node(
    expr: &Expr,
    var: &str,
    var_dim: Dimension,
    env: &DimEnv,
) -> Result<(Expr, Dimension), ExprError> {
    match expr {
        Expr::Const(q) => {
            let dim = q.dimension();
            let deriv_dim = dim_div(dim, var_dim)?;

            Ok((zero_const(deriv_dim), dim))
        }
        Expr::Var(name) => {
            let dim = env
                .get(name)
                .ok_or_else(|| ExprError::UnknownVariable(name.clone()))?;

            if name == var {
                Ok((scalar_const(1.0), dim))
            } else {
                let deriv_dim = dim_div(dim, var_dim)?;
                Ok((zero_const(deriv_dim), dim))
            }
        }
        Expr::Neg(u) => {
            let (du, u_dim) = diff_node(u, var, var_dim, env)?;

            Ok((Expr::Neg(Box::new(du)), u_dim))
        }
        Expr::Add(u, v) => {
            let (du, u_dim) = diff_node(u, var, var_dim, env)?;
            let (dv, _) = diff_node(v, var, var_dim, env)?;

            Ok((Expr::Add(Box::new(du), Box::new(dv)), u_dim))
        }
        Expr::Sub(u, v) => {
            let (du, u_dim) = diff_node(u, var, var_dim, env)?;
            let (dv, _) = diff_node(v, var, var_dim, env)?;

            Ok((Expr::Sub(Box::new(du), Box::new(dv)), u_dim))
        }
        Expr::Mul(u, v) => {
            let (du, u_dim) = diff_node(u, var, var_dim, env)?;
            let (dv, v_dim) = diff_node(v, var, var_dim, env)?;
            let out_dim = dim_mul(u_dim, v_dim)?;

            let left = Expr::Mul(Box::new(du), v.clone());
            let right = Expr::Mul(u.clone(), Box::new(dv));

            Ok((Expr::Add(Box::new(left), Box::new(right)), out_dim))
        }
        Expr::Div(u, v) => {
            let (du, u_dim) = diff_node(u, var, var_dim, env)?;
            let (dv, v_dim) = diff_node(v, var, var_dim, env)?;
            let out_dim = dim_div(u_dim, v_dim)?;

            let num = Expr::Sub(
                Box::new(Expr::Mul(Box::new(du), v.clone())),
                Box::new(Expr::Mul(u.clone(), Box::new(dv))),
            );
            let den = Expr::PowInt(v.clone(), 2);

            Ok((Expr::Div(Box::new(num), Box::new(den)), out_dim))
        }
        Expr::PowInt(u, k) => {
            let (du, u_dim) = diff_node(u, var, var_dim, env)?;
            let k = *k;
            let out_dim = dim_pow(u_dim, k)?;

            if k == 0 {
                let deriv_dim = dim_div(Dimension::DIMENSIONLESS, var_dim)?;
                return Ok((zero_const(deriv_dim), out_dim));
            }

            if k == 1 {
                return Ok((du, out_dim));
            }

            let k_minus_1 = k.checked_sub(1).ok_or(ExprError::DimensionOverflow)?;
            let _ = dim_pow(u_dim, k_minus_1)?;

            let factor = Expr::Mul(
                Box::new(scalar_const(f64::from(k))),
                Box::new(Expr::PowInt(u.clone(), k_minus_1)),
            );

            Ok((Expr::Mul(Box::new(factor), Box::new(du)), out_dim))
        }
        Expr::Pow(u, v) => {
            let (du, _) = diff_node(u, var, var_dim, env)?;
            let (dv, _) = diff_node(v, var, var_dim, env)?;

            let (du_simp, _) = simplify_node(&du, env);
            let (dv_simp, _) = simplify_node(&dv, env);

            if is_zero_const(&dv_simp) {
                let v_minus_1 = Expr::Sub(v.clone(), Box::new(scalar_const(1.0)));
                let powered = Expr::Pow(u.clone(), Box::new(v_minus_1));
                let term = Expr::Mul(v.clone(), Box::new(powered));

                return Ok((
                    Expr::Mul(Box::new(term), Box::new(du_simp)),
                    Dimension::DIMENSIONLESS,
                ));
            }

            let power = Expr::Pow(u.clone(), v.clone());
            let ln_u = Expr::Unary(UnaryOp::Ln, u.clone());

            if is_zero_const(&du_simp) {
                let inner = Expr::Mul(Box::new(ln_u), Box::new(dv_simp));

                return Ok((
                    Expr::Mul(Box::new(power), Box::new(inner)),
                    Dimension::DIMENSIONLESS,
                ));
            }

            let term_v = Expr::Mul(Box::new(dv_simp), Box::new(ln_u));
            let term_u = Expr::Div(Box::new(Expr::Mul(v.clone(), Box::new(du_simp))), u.clone());
            let bracket = Expr::Add(Box::new(term_v), Box::new(term_u));

            Ok((
                Expr::Mul(Box::new(power), Box::new(bracket)),
                Dimension::DIMENSIONLESS,
            ))
        }
        Expr::Unary(op, u) => {
            let (du, u_dim) = diff_node(u, var, var_dim, env)?;

            match op {
                UnaryOp::Sqrt => {
                    let out_dim = dim_sqrt(u_dim)?;
                    let denom = Expr::Mul(
                        Box::new(scalar_const(2.0)),
                        Box::new(Expr::Unary(UnaryOp::Sqrt, u.clone())),
                    );

                    Ok((Expr::Div(Box::new(du), Box::new(denom)), out_dim))
                }
                UnaryOp::Abs => {
                    let sign = Expr::Div(u.clone(), Box::new(Expr::Unary(UnaryOp::Abs, u.clone())));

                    Ok((Expr::Mul(Box::new(sign), Box::new(du)), u_dim))
                }
                UnaryOp::Sin => {
                    let cos_u = Expr::Unary(UnaryOp::Cos, u.clone());

                    Ok((
                        Expr::Mul(Box::new(cos_u), Box::new(du)),
                        Dimension::DIMENSIONLESS,
                    ))
                }
                UnaryOp::Cos => {
                    let neg_sin = Expr::Neg(Box::new(Expr::Unary(UnaryOp::Sin, u.clone())));

                    Ok((
                        Expr::Mul(Box::new(neg_sin), Box::new(du)),
                        Dimension::DIMENSIONLESS,
                    ))
                }
                UnaryOp::Tan => {
                    let cos_sq = Expr::PowInt(Box::new(Expr::Unary(UnaryOp::Cos, u.clone())), 2);

                    Ok((
                        Expr::Div(Box::new(du), Box::new(cos_sq)),
                        Dimension::DIMENSIONLESS,
                    ))
                }
                UnaryOp::Exp => {
                    let exp_u = Expr::Unary(UnaryOp::Exp, u.clone());

                    Ok((
                        Expr::Mul(Box::new(exp_u), Box::new(du)),
                        Dimension::DIMENSIONLESS,
                    ))
                }
                UnaryOp::Ln => Ok((Expr::Div(Box::new(du), u.clone()), Dimension::DIMENSIONLESS)),
                UnaryOp::Log10 => {
                    let denom = Expr::Mul(Box::new(scalar_const(f64::LN_10)), u.clone());

                    Ok((
                        Expr::Div(Box::new(du), Box::new(denom)),
                        Dimension::DIMENSIONLESS,
                    ))
                }
                UnaryOp::Db20 => {
                    let num = Expr::Mul(Box::new(scalar_const(20.0)), Box::new(du));
                    let denom = Expr::Mul(Box::new(scalar_const(f64::LN_10)), u.clone());

                    Ok((
                        Expr::Div(Box::new(num), Box::new(denom)),
                        Dimension::DIMENSIONLESS,
                    ))
                }
                UnaryOp::Db10 => {
                    let num = Expr::Mul(Box::new(scalar_const(10.0)), Box::new(du));
                    let denom = Expr::Mul(Box::new(scalar_const(f64::LN_10)), u.clone());

                    Ok((
                        Expr::Div(Box::new(num), Box::new(denom)),
                        Dimension::DIMENSIONLESS,
                    ))
                }
            }
        }
    }
}

fn eval_node(
    expr: &Expr,
    env: &DimEnv,
    values: &BTreeMap<String, DynQuantity>,
) -> Result<f64, ExprError> {
    let val = match expr {
        Expr::Const(q) => {
            if !q.is_finite() {
                return Err(ExprError::NonFiniteValue);
            }

            q.si()
        }
        Expr::Var(name) => {
            let expected = env
                .get(name)
                .ok_or_else(|| ExprError::UnknownVariable(name.clone()))?;

            let actual = values
                .get(name)
                .ok_or_else(|| ExprError::UnknownVariable(name.clone()))?;

            if actual.dimension() != expected {
                return Err(ExprError::DimensionMismatch {
                    op: "var",
                    lhs: expected,
                    rhs: actual.dimension(),
                });
            }

            if !actual.is_finite() {
                return Err(ExprError::NonFiniteValue);
            }

            actual.si()
        }
        Expr::Neg(inner) => -eval_node(inner, env, values)?,
        Expr::Add(lhs, rhs) => eval_node(lhs, env, values)? + eval_node(rhs, env, values)?,
        Expr::Sub(lhs, rhs) => eval_node(lhs, env, values)? - eval_node(rhs, env, values)?,
        Expr::Mul(lhs, rhs) => eval_node(lhs, env, values)? * eval_node(rhs, env, values)?,
        Expr::Div(lhs, rhs) => {
            let a = eval_node(lhs, env, values)?;
            let b = eval_node(rhs, env, values)?;

            if b == 0.0 {
                return Err(ExprError::DivisionByZero);
            }

            a / b
        }
        Expr::PowInt(base, k) => {
            let a = eval_node(base, env, values)?;
            let k = *k;

            if a == 0.0 && k < 0 {
                return Err(ExprError::DivisionByZero);
            }

            Elementary::powi(a, k)
        }
        Expr::Pow(base, exp) => {
            let a = eval_node(base, env, values)?;
            let b = eval_node(exp, env, values)?;

            eval_pow(a, b)?
        }
        Expr::Unary(op, inner) => {
            let a = eval_node(inner, env, values)?;

            eval_unary(*op, a)?
        }
    };

    if !val.is_finite() {
        return Err(ExprError::NonFiniteValue);
    }

    Ok(val)
}

fn eval_pow(base: f64, exp: f64) -> Result<f64, ExprError> {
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

fn eval_unary(op: UnaryOp, arg: f64) -> Result<f64, ExprError> {
    match op {
        UnaryOp::Sin => Ok(Elementary::sin(arg)),
        UnaryOp::Cos => Ok(Elementary::cos(arg)),
        UnaryOp::Tan => {
            let out = Elementary::tan(arg);
            if !out.is_finite() {
                return Err(ExprError::DomainError("tan pole encountered"));
            }

            Ok(out)
        }
        UnaryOp::Exp => Ok(Elementary::exp(arg)),
        UnaryOp::Ln => {
            if arg <= 0.0 {
                return Err(ExprError::DomainError("ln requires a positive argument"));
            }

            Ok(Elementary::ln(arg))
        }
        UnaryOp::Log10 => {
            if arg <= 0.0 {
                return Err(ExprError::DomainError("log10 requires a positive argument"));
            }

            Ok(Elementary::log10(arg))
        }
        UnaryOp::Abs => Ok(Magnitude::abs(arg)),
        UnaryOp::Db20 => {
            if arg <= 0.0 {
                return Err(ExprError::DomainError("db20 requires a positive argument"));
            }

            Ok(20.0 * Elementary::log10(arg))
        }
        UnaryOp::Db10 => {
            if arg <= 0.0 {
                return Err(ExprError::DomainError("db10 requires a positive argument"));
            }

            Ok(10.0 * Elementary::log10(arg))
        }
        UnaryOp::Sqrt => {
            if arg < 0.0 {
                return Err(ExprError::DomainError(
                    "sqrt requires a non-negative argument",
                ));
            }

            Ok(Elementary::sqrt(arg))
        }
    }
}
