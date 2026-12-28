//! Second-order automatic differentiation via hyper-dual numbers and
//! Forward-over-Reverse (FoR) Wengert tapes.
//!
//! [`HyperDual<F>`] represents `value + eps1 ε₁ + eps2 ε₂ + eps12 ε₁ε₂` with
//! `ε₁² = ε₂² = 0` and `ε₁ε₂ = ε₂ε₁ ≠ 0`. Evaluating a smooth scalar model on
//! hyper-dual inputs produces exact first and second derivatives without
//! finite-difference step tuning or subtractive cancellation:
//!
//! - [`second_derivative`] / [`try_second_derivative`] compute a typed univariate
//!   [`SecondDerivative`] in a single evaluation.
//! - [`hessian`] / [`try_hessian`] compute a typed multivariate [`TypedHessian`]
//!   over any [`thaum::QuantitySpace`] in `N * (N + 1) / 2` evaluations.
//! - [`hessian_dynamic`] / [`try_hessian_dynamic`] compute a runtime-sized
//!   [`DynamicHessian`] over `&[F]` slices.
//! - [`DualReverseTape`] / [`DualRevVar`] power `O(N)` Forward-over-Reverse
//!   Hessians ([`hessian_forward_over_reverse`], [`try_hessian_forward_over_reverse`],
//!   [`hessian_forward_over_reverse_dynamic`], [`try_hessian_forward_over_reverse_dynamic`])
//!   and single-pass Hessian-vector products ([`hvp`], [`try_hvp`], [`hvp_dynamic`],
//!   [`try_hvp_dynamic`]).

mod checked;
mod dual_checked;
mod dual_elementary;
mod dual_tape;
mod elementary;
mod forward_over_reverse;
mod hessian;
mod number;

pub use self::dual_tape::{DualRevVar, DualReverseTape};
pub use self::forward_over_reverse::{
    DynamicHessianVectorProduct, TypedHessianVectorProduct, hessian_forward_over_reverse,
    hessian_forward_over_reverse_dynamic, hvp, hvp_dynamic, try_hessian_forward_over_reverse,
    try_hessian_forward_over_reverse_dynamic, try_hvp, try_hvp_dynamic,
};
pub use self::hessian::{
    DynamicHessian, SecondDerivative, TypedHessian, hessian, hessian_dynamic, second_derivative,
    try_hessian, try_hessian_dynamic, try_second_derivative,
};
pub use self::number::HyperDual;
