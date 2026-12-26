//! Exact rational Buckingham Π theorem dimensional-analysis solver.
//!
//! Uses exact `i128` rational Gauss-Jordan elimination (RREF) over the `8 × n`
//! SI base-dimension exponent matrix so emitted dimensionless groups carry zero
//! floating-point error and satisfy `∑ e_j · dim(v_j) == [0; 8]` identically.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use thaum::parsing::Dimension;
use thaum::{DynQuantity, Elementary};

use crate::ExprError;

const DIM_ROWS: usize = 8;

/// Named physical variable participating in a Buckingham Π analysis.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PiVariable {
    /// Symbolic variable name (for example `"rho"`, `"v"`, `"L"`, `"mu"`).
    pub name: String,
    /// Physical SI dimension of this variable.
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_dim::dim"))]
    pub dimension: Dimension,
}

impl PiVariable {
    /// Construct a new [`PiVariable`] with the given name and [`Dimension`].
    #[must_use]
    pub fn new(name: impl Into<String>, dimension: Dimension) -> Self {
        Self {
            name: name.into(),
            dimension,
        }
    }
}

/// Reduced exact rational exponent `num / den` with `den > 0` and `gcd(|num|, den) == 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RationalExponent {
    /// Reduced numerator.
    pub num: i64,
    /// Strictly positive reduced denominator (`den > 0`).
    pub den: i64,
}

impl RationalExponent {
    /// Construct a reduced [`RationalExponent`], normalizing the sign so `den > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::DivisionByZero`] if `den == 0` or
    /// [`ExprError::DimensionOverflow`] if negating `i64::MIN` overflows.
    pub fn new(num: i64, den: i64) -> Result<Self, ExprError> {
        let rat = Rat::new(i128::from(num), i128::from(den))?;

        Self::from_rat(rat)
    }

    fn from_rat(rat: Rat) -> Result<Self, ExprError> {
        let num = i64::try_from(rat.num).map_err(|_| ExprError::DimensionOverflow)?;
        let den = i64::try_from(rat.den).map_err(|_| ExprError::DimensionOverflow)?;

        Ok(Self { num, den })
    }

    /// Return `true` if the exponent equals zero.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.num == 0
    }

    /// Return `true` if the exponent equals `1`.
    #[must_use]
    pub const fn is_one(self) -> bool {
        self.num == 1 && self.den == 1
    }

    /// Convert this rational exponent to `f64`.
    #[must_use]
    pub fn as_f64(self) -> f64 {
        (self.num as f64) / (self.den as f64)
    }
}

impl fmt::Display for RationalExponent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

/// One dimensionless Buckingham Π group from the nullspace of the dimension matrix.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PiGroup {
    /// Exact rational exponents for each participating variable with a non-zero exponent,
    /// normalized so the free variable carries exponent `+1`.
    pub terms: Vec<(String, RationalExponent)>,
    /// Primitive integer exponents obtained by clearing denominators and dividing by the
    /// GCD, with a strictly positive exponent on the free variable.
    pub integer_terms: Vec<(String, i64)>,
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_dim::dim_map"))]
    dimensions: BTreeMap<String, Dimension>,
}

impl PiGroup {
    /// Borrow the exact rational-exponent terms of this dimensionless group.
    #[must_use]
    pub fn terms(&self) -> &[(String, RationalExponent)] {
        &self.terms
    }

    /// Borrow the primitive integer-exponent terms of this dimensionless group.
    #[must_use]
    pub fn integer_terms(&self) -> &[(String, i64)] {
        &self.integer_terms
    }

    /// Evaluate the dimensionless Π group using its primitive integer exponents
    /// (`integer_terms`, matching [`Self::format_formula`]).
    ///
    /// Validates that every participating variable is present in `values`,
    /// carries a finite SI value, and matches its declared physical [`Dimension`].
    ///
    /// # Errors
    ///
    /// Returns [`ExprError::UnknownVariable`] if a variable is missing from `values`,
    /// [`ExprError::DimensionMismatch`] if a variable has the wrong [`Dimension`],
    /// [`ExprError::DivisionByZero`] if a variable with a negative exponent is zero,
    /// [`ExprError::DimensionOverflow`] if an integer exponent exceeds `i32`, or
    /// [`ExprError::NonFiniteValue`] if any input or result is non-finite.
    pub fn evaluate(&self, values: &BTreeMap<String, DynQuantity>) -> Result<f64, ExprError> {
        let mut acc = 1.0_f64;

        for (name, exp) in &self.integer_terms {
            let exp = *exp;
            let quantity = values
                .get(name)
                .ok_or_else(|| ExprError::UnknownVariable(name.clone()))?;

            if let Some(&expected_dim) = self.dimensions.get(name)
                && quantity.dimension() != expected_dim
            {
                return Err(ExprError::DimensionMismatch {
                    op: "pi",
                    lhs: expected_dim,
                    rhs: quantity.dimension(),
                });
            }

            if !quantity.is_finite() {
                return Err(ExprError::NonFiniteValue);
            }

            let si = quantity.si();
            if si == 0.0 && exp < 0 {
                return Err(ExprError::DivisionByZero);
            }

            let exp_i32 = i32::try_from(exp).map_err(|_| ExprError::DimensionOverflow)?;
            acc *= Elementary::powi(si, exp_i32);

            if !acc.is_finite() {
                return Err(ExprError::NonFiniteValue);
            }
        }

        Ok(acc)
    }

    /// Format this Π group as a readable scaling formula over its primitive integer
    /// exponents (for example `"rho * v * L / mu"` or `"f * mu * sigma * delta^2"`).
    #[must_use]
    pub fn format_formula(&self) -> String {
        let mut num_parts = Vec::new();
        let mut den_parts = Vec::new();

        for (name, exp) in &self.integer_terms {
            let exp = *exp;
            if exp > 0 {
                if exp == 1 {
                    num_parts.push(name.clone());
                } else {
                    num_parts.push(format!("{name}^{exp}"));
                }
            } else if exp < 0 {
                let p = exp.unsigned_abs();
                if p == 1 {
                    den_parts.push(name.clone());
                } else {
                    den_parts.push(format!("{name}^{p}"));
                }
            }
        }

        let num_str = if num_parts.is_empty() {
            String::from("1")
        } else {
            num_parts.join(" * ")
        };

        if den_parts.is_empty() {
            num_str
        } else if den_parts.len() == 1 {
            format!("{num_str} / {}", den_parts[0])
        } else {
            format!("{num_str} / ({})", den_parts.join(" * "))
        }
    }
}

/// Complete result of a Buckingham Π dimensional analysis.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BuckinghamPiResult {
    /// Rank `r` of the `8 × n` SI dimensional matrix (number of independent base dimensions).
    pub rank: usize,
    /// Names of the `r` dimensionally independent repeating basis variables.
    pub repeating_variables: Vec<String>,
    /// Independent dimensionless Π groups (`n - r` groups total).
    pub groups: Vec<PiGroup>,
}

impl BuckinghamPiResult {
    /// Rank `r` of the dimensional matrix.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Names of the repeating basis variables.
    #[must_use]
    pub fn repeating_variables(&self) -> &[String] {
        &self.repeating_variables
    }

    /// Independent dimensionless Π groups.
    #[must_use]
    pub fn groups(&self) -> &[PiGroup] {
        &self.groups
    }
}

/// Solve the Buckingham Π theorem for `variables` using automatic pivot selection.
///
/// Finds the exact rank `r` of the `8 × n` SI exponent matrix via exact `i128`
/// rational Gauss-Jordan RREF and returns `n - r` independent dimensionless
/// [`PiGroup`]s.
///
/// # Errors
///
/// Returns [`ExprError::InvalidVariableSet`] if `variables` is empty or contains
/// empty or duplicate variable names, or [`ExprError::DimensionOverflow`] if
/// exact rational arithmetic overflows `i128` or `i64`.
pub fn solve_buckingham_pi(variables: &[PiVariable]) -> Result<BuckinghamPiResult, ExprError> {
    validate_variables(variables)?;

    let n = variables.len();
    let order: Vec<usize> = (0..n).collect();

    solve_in_column_order(variables, &order)
}

/// Solve the Buckingham Π theorem using an explicit repeating-variable basis.
///
/// `repeating_indices` must index a dimensionally independent subset of
/// `variables` whose size equals the full rank `r` of the dimensional matrix.
///
/// # Errors
///
/// Returns [`ExprError::InvalidVariableSet`] if `variables` is invalid, any
/// index in `repeating_indices` is out of bounds or duplicated, or the selected
/// repeating variables do not form a full-rank dimensionally independent basis.
/// Returns [`ExprError::DimensionOverflow`] if exact rational arithmetic overflows.
pub fn solve_buckingham_pi_with_repeating(
    variables: &[PiVariable],
    repeating_indices: &[usize],
) -> Result<BuckinghamPiResult, ExprError> {
    validate_variables(variables)?;

    let n = variables.len();
    let mut chosen = BTreeSet::new();

    for &idx in repeating_indices {
        if idx >= n {
            return Err(ExprError::InvalidVariableSet(
                "repeating variable index out of bounds",
            ));
        }

        if !chosen.insert(idx) {
            return Err(ExprError::InvalidVariableSet(
                "duplicate repeating variable index",
            ));
        }
    }

    let full_order: Vec<usize> = (0..n).collect();
    let (_, full_pivots) = compute_rref(variables, &full_order)?;
    let full_rank = full_pivots.len();

    if repeating_indices.len() != full_rank {
        return Err(ExprError::InvalidVariableSet(
            "repeating variable count must equal the rank of the dimensional matrix",
        ));
    }

    let (_, basis_pivots) = compute_rref(variables, repeating_indices)?;
    if basis_pivots.len() != full_rank {
        return Err(ExprError::InvalidVariableSet(
            "selected repeating variables are not dimensionally independent",
        ));
    }

    let mut order = Vec::with_capacity(n);
    order.extend_from_slice(repeating_indices);

    for idx in 0..n {
        if !chosen.contains(&idx) {
            order.push(idx);
        }
    }

    solve_in_column_order(variables, &order)
}

fn validate_variables(variables: &[PiVariable]) -> Result<(), ExprError> {
    if variables.is_empty() {
        return Err(ExprError::InvalidVariableSet(
            "variable list must not be empty",
        ));
    }

    let mut seen = BTreeSet::new();

    for var in variables {
        if var.name.is_empty() {
            return Err(ExprError::InvalidVariableSet(
                "variable names must not be empty",
            ));
        }

        if !seen.insert(var.name.as_str()) {
            return Err(ExprError::InvalidVariableSet(
                "duplicate variable name in Buckingham Pi input",
            ));
        }
    }

    Ok(())
}

fn solve_in_column_order(
    variables: &[PiVariable],
    col_order: &[usize],
) -> Result<BuckinghamPiResult, ExprError> {
    let n = variables.len();
    let (rref, pivot_cols) = compute_rref(variables, col_order)?;
    let rank = pivot_cols.len();

    let repeating_variables: Vec<String> = pivot_cols
        .iter()
        .map(|&col| variables[col_order[col]].name.clone())
        .collect();

    let pivot_set: BTreeSet<usize> = pivot_cols.iter().copied().collect();
    let mut groups = Vec::with_capacity(n - rank);

    for free_col in 0..n {
        if pivot_set.contains(&free_col) {
            continue;
        }

        let mut null_vec = vec![Rat::ZERO; n];
        let free_orig_idx = col_order[free_col];
        null_vec[free_orig_idx] = Rat::ONE;

        for (row_idx, &pivot_col) in pivot_cols.iter().enumerate() {
            let entry = rref[row_idx][free_col];
            if !entry.is_zero() {
                let pivot_orig_idx = col_order[pivot_col];
                null_vec[pivot_orig_idx] = entry.neg()?;
            }
        }

        verify_dimensionless_exact(variables, &null_vec)?;

        let group = build_pi_group(variables, &null_vec, free_orig_idx)?;
        groups.push(group);
    }

    Ok(BuckinghamPiResult {
        rank,
        repeating_variables,
        groups,
    })
}

fn compute_rref(
    variables: &[PiVariable],
    col_order: &[usize],
) -> Result<(Vec<Vec<Rat>>, Vec<usize>), ExprError> {
    let cols = col_order.len();
    let mut matrix = vec![vec![Rat::ZERO; cols]; DIM_ROWS];

    for (c, &var_idx) in col_order.iter().enumerate() {
        let exps = variables[var_idx].dimension.to_exponents();

        for (r, &e) in exps.iter().enumerate() {
            matrix[r][c] = Rat::from_i16(e);
        }
    }

    let mut pivot_cols = Vec::new();
    let mut pivot_row = 0;

    for col in 0..cols {
        if pivot_row >= DIM_ROWS {
            break;
        }

        let Some(found_row) = (pivot_row..DIM_ROWS).find(|&r| !matrix[r][col].is_zero()) else {
            continue;
        };

        if found_row != pivot_row {
            matrix.swap(found_row, pivot_row);
        }

        let pivot_val = matrix[pivot_row][col];
        for cell in &mut matrix[pivot_row][col..cols] {
            *cell = cell.div(pivot_val)?;
        }

        for r in 0..DIM_ROWS {
            if r == pivot_row {
                continue;
            }

            let factor = matrix[r][col];
            if factor.is_zero() {
                continue;
            }

            for c in col..cols {
                let delta = factor.mul(matrix[pivot_row][c])?;
                matrix[r][c] = matrix[r][c].sub(delta)?;
            }
        }

        pivot_cols.push(col);
        pivot_row += 1;
    }

    Ok((matrix, pivot_cols))
}

fn verify_dimensionless_exact(
    variables: &[PiVariable],
    exponents: &[Rat],
) -> Result<(), ExprError> {
    for row in 0..DIM_ROWS {
        let mut sum = Rat::ZERO;

        for (var, &exp) in variables.iter().zip(exponents) {
            if exp.is_zero() {
                continue;
            }

            let coeff = Rat::from_i16(var.dimension.to_exponents()[row]);
            sum = sum.add(coeff.mul(exp)?)?;
        }

        if !sum.is_zero() {
            return Err(ExprError::DimensionOverflow);
        }
    }

    Ok(())
}

fn build_pi_group(
    variables: &[PiVariable],
    null_vec: &[Rat],
    free_orig_idx: usize,
) -> Result<PiGroup, ExprError> {
    let mut terms = Vec::new();
    let mut dimensions = BTreeMap::new();
    let mut lcm_den: u128 = 1;

    for (var, &rat) in variables.iter().zip(null_vec) {
        if rat.is_zero() {
            continue;
        }

        terms.push((var.name.clone(), RationalExponent::from_rat(rat)?));
        dimensions.insert(var.name.clone(), var.dimension);
        lcm_den = lcm_u128(lcm_den, rat.den.unsigned_abs())?;
    }

    let lcm_i128 = i128::try_from(lcm_den).map_err(|_| ExprError::DimensionOverflow)?;
    let mut scaled: Vec<(usize, i128)> = Vec::with_capacity(terms.len());
    let mut common_gcd: u128 = 0;

    for (idx, &rat) in null_vec.iter().enumerate() {
        if rat.is_zero() {
            continue;
        }

        let mult = lcm_i128 / rat.den;
        let val = rat
            .num
            .checked_mul(mult)
            .ok_or(ExprError::DimensionOverflow)?;

        common_gcd = gcd_u128(common_gcd, val.unsigned_abs());
        scaled.push((idx, val));
    }

    let gcd_i128 = i128::try_from(common_gcd.max(1)).map_err(|_| ExprError::DimensionOverflow)?;
    let free_sign_neg = scaled
        .iter()
        .find(|&&(idx, _)| idx == free_orig_idx)
        .is_some_and(|&(_, v)| v < 0);

    let mut integer_terms = Vec::with_capacity(scaled.len());

    for (idx, val) in scaled {
        let mut reduced = val / gcd_i128;
        if free_sign_neg {
            reduced = reduced.checked_neg().ok_or(ExprError::DimensionOverflow)?;
        }

        let exp_i64 = i64::try_from(reduced).map_err(|_| ExprError::DimensionOverflow)?;
        integer_terms.push((variables[idx].name.clone(), exp_i64));
    }

    Ok(PiGroup {
        terms,
        integer_terms,
        dimensions,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rat {
    num: i128,
    den: i128,
}

impl Rat {
    const ZERO: Self = Self { num: 0, den: 1 };
    const ONE: Self = Self { num: 1, den: 1 };

    const fn from_i16(v: i16) -> Self {
        Self {
            num: v as i128,
            den: 1,
        }
    }

    const fn is_zero(self) -> bool {
        self.num == 0
    }

    fn new(mut num: i128, mut den: i128) -> Result<Self, ExprError> {
        if den == 0 {
            return Err(ExprError::DivisionByZero);
        }

        if num == 0 {
            return Ok(Self::ZERO);
        }

        if den < 0 {
            num = num.checked_neg().ok_or(ExprError::DimensionOverflow)?;
            den = den.checked_neg().ok_or(ExprError::DimensionOverflow)?;
        }

        let g = gcd_u128(num.unsigned_abs(), den.unsigned_abs());
        let g_i128 = i128::try_from(g).map_err(|_| ExprError::DimensionOverflow)?;

        Ok(Self {
            num: num / g_i128,
            den: den / g_i128,
        })
    }

    fn neg(self) -> Result<Self, ExprError> {
        let num = self.num.checked_neg().ok_or(ExprError::DimensionOverflow)?;

        Ok(Self { num, den: self.den })
    }

    fn add(self, rhs: Self) -> Result<Self, ExprError> {
        if self.is_zero() {
            return Ok(rhs);
        }

        if rhs.is_zero() {
            return Ok(self);
        }

        let g = gcd_u128(self.den.unsigned_abs(), rhs.den.unsigned_abs());
        let g_i128 = i128::try_from(g).map_err(|_| ExprError::DimensionOverflow)?;
        let a_den = self.den / g_i128;
        let b_den = rhs.den / g_i128;

        let lhs_scaled = self
            .num
            .checked_mul(b_den)
            .ok_or(ExprError::DimensionOverflow)?;
        let rhs_scaled = rhs
            .num
            .checked_mul(a_den)
            .ok_or(ExprError::DimensionOverflow)?;
        let num = lhs_scaled
            .checked_add(rhs_scaled)
            .ok_or(ExprError::DimensionOverflow)?;
        let den = a_den
            .checked_mul(rhs.den)
            .ok_or(ExprError::DimensionOverflow)?;

        Self::new(num, den)
    }

    fn sub(self, rhs: Self) -> Result<Self, ExprError> {
        self.add(rhs.neg()?)
    }

    fn mul(self, rhs: Self) -> Result<Self, ExprError> {
        if self.is_zero() || rhs.is_zero() {
            return Ok(Self::ZERO);
        }

        let g1 = gcd_u128(self.num.unsigned_abs(), rhs.den.unsigned_abs());
        let g2 = gcd_u128(rhs.num.unsigned_abs(), self.den.unsigned_abs());
        let g1_i = i128::try_from(g1).map_err(|_| ExprError::DimensionOverflow)?;
        let g2_i = i128::try_from(g2).map_err(|_| ExprError::DimensionOverflow)?;

        let num = (self.num / g1_i)
            .checked_mul(rhs.num / g2_i)
            .ok_or(ExprError::DimensionOverflow)?;
        let den = (self.den / g2_i)
            .checked_mul(rhs.den / g1_i)
            .ok_or(ExprError::DimensionOverflow)?;

        Self::new(num, den)
    }

    fn div(self, rhs: Self) -> Result<Self, ExprError> {
        if rhs.is_zero() {
            return Err(ExprError::DivisionByZero);
        }

        let inv = Self::new(rhs.den, rhs.num)?;

        self.mul(inv)
    }
}

const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }

    a
}

fn lcm_u128(a: u128, b: u128) -> Result<u128, ExprError> {
    if a == 0 || b == 0 {
        return Ok(0);
    }

    let g = gcd_u128(a, b);

    (a / g).checked_mul(b).ok_or(ExprError::DimensionOverflow)
}
