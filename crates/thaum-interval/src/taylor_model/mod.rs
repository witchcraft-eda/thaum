//! Certified typed univariate and multivariate Taylor Models.
//!
//! Taylor Models eliminate the classic interval dependency problem while
//! preserving compile-time physical quantity kinds and outward-rounded
//! mathematical certification:
//!
//! - [`TypedTaylorModel`] wraps [`RawTaylorModel`](broomstick_interval::TaylorModel)
//!   with typed input domain `Enclosure<X>` and typed output kind `Y` over
//!   normalized $t \in [-1, 1]$ up to polynomial degree `N - 1`.
//! - [`MultiTaylorModel`] implements a stack-allocated, `#![no_std]`
//!   2nd-order multivariate certified Taylor Model over $t \in [-1, 1]^V$ for
//!   worst-case corner analysis (WCA) across `V` independent physical
//!   parameters that may each carry a distinct unit.
//!
//! Pure `#![no_std]` with `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use crate::EnclosureValue;

mod helpers;
mod multi_arithmetic;
mod multi_elementary;
mod multi_enclosure;
mod multivariate;
mod univariate;

pub use self::multivariate::{MultiTaylorDomain, MultiTaylorModel};
pub use self::univariate::TypedTaylorModel;

mod sealed {
    pub trait Sealed {}
}

/// Sealed helper trait for dimensionless quantities accepted by transcendental
/// and integer-power Taylor Model operations (`powi`, `exp`, `ln`).
pub trait DimensionlessEnclosure: EnclosureValue + sealed::Sealed {}

/// Sealed helper trait for quantities accepted by trigonometric Taylor Model
/// operations (`sin`, `cos`): dimensionless values and typed angles.
pub trait TrigEnclosure: EnclosureValue + sealed::Sealed {
    /// Dimensionless output quantity produced by `sin` and `cos`.
    type Output: EnclosureValue<Scalar = Self::Scalar>;
}

macro_rules! impl_dimensionless_enclosure {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}

            impl DimensionlessEnclosure for $ty {}

            impl TrigEnclosure for $ty {
                type Output = Self;
            }
        )+
    };
}

impl_dimensionless_enclosure!(
    f32,
    f64,
    thaum::Number<f32>,
    thaum::Number<f64>,
    thaum::f32::Ratio,
    thaum::f64::Ratio,
);

impl sealed::Sealed for thaum::f32::Angle {}

impl TrigEnclosure for thaum::f32::Angle {
    type Output = thaum::Number<f32>;
}

impl sealed::Sealed for thaum::f64::Angle {}

impl TrigEnclosure for thaum::f64::Angle {
    type Output = thaum::Number<f64>;
}
