#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![forbid(unsafe_code)]
//! Compiled dimensional expressions, symbolic differentiation, Signal Temporal
//! Logic (`STL`) quantitative robustness, and exact rational Buckingham Π analysis.
//!
//! All modules operate in pure `#![no_std]` + `alloc` environments without
//! unsafe code.
//!
//! ```
//! use std::collections::BTreeMap;
//!
//! use thaum::DynQuantity;
//! use thaum::f64::{farad, henry};
//! use thaum::parsing::Dimension;
//! use thaum_expr::{DimEnv, TypedExpr};
//!
//! let env = DimEnv::new()
//!     .bind("L", Dimension::INDUCTANCE)
//!     .bind("C", Dimension::CAPACITANCE);
//!
//! let freq = TypedExpr::compile("1 / (2 * pi * sqrt(L * C))", &env)?;
//! assert_eq!(freq.dimension(), Dimension::INVERSE_TIME);
//!
//! let mut values = BTreeMap::new();
//! values.insert("L".to_owned(), DynQuantity::from(1e-6 * henry));
//! values.insert("C".to_owned(), DynQuantity::from(1e-9 * farad));
//!
//! let f0 = freq.evaluate(&values)?;
//! assert!((f0.si() - 5_032_921.210_448_704).abs() < 1e-6);
//! # Ok::<(), thaum_expr::ExprError>(())
//! ```

#[cfg(all(doctest, feature = "std"))]
#[doc = include_str!("../README.md")]
mod readme {}

extern crate alloc;
#[cfg(all(test, not(feature = "std")))]
extern crate std;

use alloc::string::String;

use thaum::parsing::Dimension;

pub mod ast;
pub mod buckingham;
pub mod parser;
pub mod stl;
pub mod vm;

pub use ast::{DimEnv, Expr, TypedExpr, UnaryOp};
pub use buckingham::{
    BuckinghamPiResult, PiGroup, PiVariable, RationalExponent, solve_buckingham_pi,
    solve_buckingham_pi_with_repeating,
};
pub use parser::parse_expr;
pub use stl::{
    CompareOp, CompiledStlFormula, StlFormula, StlPredicate, StlSignal, StlTrace, StlTraceSoA,
    StlWorkspace, TimeInterval,
};
pub use vm::{CompiledExpr, CompiledExprWorkspace, VM_TILE_LEN};

/// Error returned while parsing, type-checking, differentiating, evaluating,
/// monitoring STL formulas, or solving Buckingham Π groups.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ExprError {
    /// Syntax or literal error encountered while parsing an expression.
    #[error("parse error at byte {position}: {message}")]
    Parse {
        /// Zero-based byte offset in the input source string.
        position: usize,
        /// Human-readable description of the parse error.
        message: String,
    },
    /// Reference to a variable not present in the environment or value map.
    #[error("unknown variable '{0}'")]
    UnknownVariable(String),
    /// Physical dimensions of two operands or a variable binding do not match.
    #[error("dimension mismatch for '{op}': lhs {lhs:?} != rhs {rhs:?}")]
    DimensionMismatch {
        /// Operator, comparator, or binding context where the mismatch occurred.
        op: &'static str,
        /// Left-hand or expected physical dimension.
        lhs: Dimension,
        /// Right-hand or actual physical dimension.
        rhs: Dimension,
    },
    /// A transcendental, logarithmic, or non-integer power operation received a non-dimensionless input.
    #[error("function '{func}' requires a dimensionless argument, got {actual:?}")]
    NonDimensionlessArgument {
        /// Function or operator name.
        func: &'static str,
        /// Actual physical dimension of the argument.
        actual: Dimension,
    },
    /// Taking an integer root would produce a fractional base-dimension exponent.
    #[error("dimension {dimension:?} is not divisible by {divisor}")]
    FractionalDimensionExponent {
        /// Operand physical dimension.
        dimension: Dimension,
        /// Root divisor (for example `2` for square root).
        divisor: i16,
    },
    /// Combining or scaling physical dimension exponents overflowed `i16`.
    #[error("physical dimension exponent overflow")]
    DimensionOverflow,
    /// Division by zero or zero raised to a negative power.
    #[error("division by zero")]
    DivisionByZero,
    /// Input lies outside the real domain of an elementary operation.
    #[error("domain error: {0}")]
    DomainError(&'static str),
    /// A literal, input quantity, or evaluated scalar was NaN or infinite.
    #[error("non-finite floating-point value")]
    NonFiniteValue,
    /// An STL trace had no samples or empty signal data.
    #[error("STL trace cannot be empty")]
    EmptyTrace,
    /// An STL time interval or sample timeline was negative, inverted, non-finite, or non-monotonic.
    #[error("invalid STL time interval or non-monotonic timeline")]
    InvalidTimeInterval,
    /// Invalid variable set or repeating-variable basis passed to the Buckingham Π solver.
    #[error("invalid variable set: {0}")]
    InvalidVariableSet(&'static str),
}

pub(crate) fn dim_mul(lhs: Dimension, rhs: Dimension) -> Result<Dimension, ExprError> {
    lhs.product(rhs).map_err(|_| ExprError::DimensionOverflow)
}

pub(crate) fn dim_div(lhs: Dimension, rhs: Dimension) -> Result<Dimension, ExprError> {
    let a = lhs.to_exponents();
    let b = rhs.to_exponents();
    let mut out = [0_i16; 8];

    for i in 0..8 {
        out[i] = a[i].checked_sub(b[i]).ok_or(ExprError::DimensionOverflow)?;
    }

    Ok(Dimension::from_exponents(out))
}

pub(crate) fn dim_pow(dim: Dimension, exponent: i32) -> Result<Dimension, ExprError> {
    let base = dim.to_exponents();
    let exp_i64 = i64::from(exponent);
    let mut out = [0_i16; 8];

    for i in 0..8 {
        if base[i] == 0 {
            continue;
        }

        let scaled = i64::from(base[i])
            .checked_mul(exp_i64)
            .ok_or(ExprError::DimensionOverflow)?;

        out[i] = i16::try_from(scaled).map_err(|_| ExprError::DimensionOverflow)?;
    }

    Ok(Dimension::from_exponents(out))
}

pub(crate) fn dim_sqrt(dim: Dimension) -> Result<Dimension, ExprError> {
    let base = dim.to_exponents();
    let mut out = [0_i16; 8];

    for i in 0..8 {
        if base[i] % 2 != 0 {
            return Err(ExprError::FractionalDimensionExponent {
                dimension: dim,
                divisor: 2,
            });
        }

        out[i] = base[i] / 2;
    }

    Ok(Dimension::from_exponents(out))
}

#[cfg(feature = "serde")]
pub(crate) mod serde_dim {
    use alloc::collections::BTreeMap;
    use alloc::string::String;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use thaum::parsing::Dimension;

    pub(crate) mod dim {
        use super::*;

        pub(crate) fn serialize<S: Serializer>(
            value: &Dimension,
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            value.to_exponents().serialize(serializer)
        }

        pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Dimension, D::Error> {
            let exponents = <[i16; 8]>::deserialize(deserializer)?;

            Ok(Dimension::from_exponents(exponents))
        }
    }

    pub(crate) mod dim_map {
        use super::*;

        pub(crate) fn serialize<S: Serializer>(
            map: &BTreeMap<String, Dimension>,
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            let raw: BTreeMap<&String, [i16; 8]> =
                map.iter().map(|(k, v)| (k, v.to_exponents())).collect();

            raw.serialize(serializer)
        }

        pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<BTreeMap<String, Dimension>, D::Error> {
            let raw = BTreeMap::<String, [i16; 8]>::deserialize(deserializer)?;

            Ok(raw
                .into_iter()
                .map(|(k, v)| (k, Dimension::from_exponents(v)))
                .collect())
        }
    }
}
