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
//!   over any [`QuantitySpace`] in `N * (N + 1) / 2` evaluations.
//! - [`hessian_dynamic`] / [`try_hessian_dynamic`] compute a runtime-sized
//!   [`DynamicHessian`] over `&[F]` slices.
//! - [`DualReverseTape`] / [`DualRevVar`] power `O(N)` Forward-over-Reverse
//!   Hessians ([`hessian_forward_over_reverse`], [`try_hessian_forward_over_reverse`],
//!   [`hessian_forward_over_reverse_dynamic`], [`try_hessian_forward_over_reverse_dynamic`])
//!   and single-pass Hessian-vector products ([`hvp`], [`try_hvp`], [`hvp_dynamic`],
//!   [`try_hvp_dynamic`]).

use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::fmt::{self, Display};
use core::marker::PhantomData;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use broomstick_differentiation::{Dual as ScalarDual, ReverseError};
use thaum::{
    Arithmetic, Conjugate, Coordinate, Elementary, Field, Float, Magnitude, One, QuantitySpace,
    RealScalar, Zero,
};

use super::{
    CheckedBranch, DifferentiationError as Error, LinearizationError, RealFunctions, SquareRoot,
};

/// Second-order forward-mode hyper-dual number
/// `value + eps1 ε₁ + eps2 ε₂ + eps12 ε₁ε₂` (`ε₁² = ε₂² = 0`, `ε₁ε₂ = ε₂ε₁ ≠ 0`).
///
/// Equality compares all four components; no ordering is implemented so branch
/// decisions remain explicit on [`Self::value`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[must_use]
pub struct HyperDual<F> {
    /// Primal value `f(x)`.
    pub value: F,
    /// First-order tangent along direction `ε₁`.
    pub eps1: F,
    /// First-order tangent along direction `ε₂`.
    pub eps2: F,
    /// Second-order (mixed) derivative component along `ε₁ε₂`.
    pub eps12: F,
}

impl<F> HyperDual<F> {
    /// Construct a hyper-dual number from all four components.
    #[inline]
    pub const fn new(value: F, eps1: F, eps2: F, eps12: F) -> Self {
        Self {
            value,
            eps1,
            eps2,
            eps12,
        }
    }

    /// Lift a constant with all derivative components equal to zero.
    #[inline]
    pub const fn constant(value: F) -> Self
    where
        F: Zero,
    {
        Self {
            value,
            eps1: F::ZERO,
            eps2: F::ZERO,
            eps12: F::ZERO,
        }
    }

    /// Seed a univariate independent variable (`eps1 = 1`, `eps2 = 1`, `eps12 = 0`)
    /// so `eps1` (and `eps2`) yields `f'(x)` and `eps12` yields `f''(x)`.
    #[inline]
    pub const fn variable(value: F) -> Self
    where
        F: Zero + One,
    {
        Self {
            value,
            eps1: F::ONE,
            eps2: F::ONE,
            eps12: F::ZERO,
        }
    }

    /// Seed the first differentiation direction (`eps1 = 1`, `eps2 = 0`, `eps12 = 0`)
    /// for computing mixed partial derivatives `∂²f / (∂x_i ∂x_j)`.
    #[inline]
    pub const fn partial1(value: F) -> Self
    where
        F: Zero + One,
    {
        Self {
            value,
            eps1: F::ONE,
            eps2: F::ZERO,
            eps12: F::ZERO,
        }
    }

    /// Seed the second differentiation direction (`eps1 = 0`, `eps2 = 1`, `eps12 = 0`)
    /// for computing mixed partial derivatives `∂²f / (∂x_i ∂x_j)`.
    #[inline]
    pub const fn partial2(value: F) -> Self
    where
        F: Zero + One,
    {
        Self {
            value,
            eps1: F::ZERO,
            eps2: F::ONE,
            eps12: F::ZERO,
        }
    }

    /// Copy out the primal value.
    #[inline]
    #[must_use]
    pub const fn value(&self) -> F
    where
        F: Copy,
    {
        self.value
    }

    /// Copy out the `ε₁` first-order tangent.
    #[inline]
    #[must_use]
    pub const fn eps1(&self) -> F
    where
        F: Copy,
    {
        self.eps1
    }

    /// Copy out the `ε₂` first-order tangent.
    #[inline]
    #[must_use]
    pub const fn eps2(&self) -> F
    where
        F: Copy,
    {
        self.eps2
    }

    /// Copy out the `ε₁ε₂` second-order derivative component.
    #[inline]
    #[must_use]
    pub const fn eps12(&self) -> F
    where
        F: Copy,
    {
        self.eps12
    }

    /// Deconstruct into `(value, eps1, eps2, eps12)`.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (F, F, F, F) {
        (self.value, self.eps1, self.eps2, self.eps12)
    }
}

impl<F: Display> Display for HyperDual<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} + {}ε₁ + {}ε₂ + {}ε₁ε₂",
            self.value, self.eps1, self.eps2, self.eps12
        )
    }
}

impl<F: Zero> From<F> for HyperDual<F> {
    #[inline]
    fn from(value: F) -> Self {
        Self::constant(value)
    }
}

impl<F: Zero> Zero for HyperDual<F> {
    const ZERO: Self = Self {
        value: F::ZERO,
        eps1: F::ZERO,
        eps2: F::ZERO,
        eps12: F::ZERO,
    };

    #[inline]
    fn is_zero(&self) -> bool {
        self.value.is_zero() && self.eps1.is_zero() && self.eps2.is_zero() && self.eps12.is_zero()
    }
}

impl<F: Float> One for HyperDual<F> {
    const ONE: Self = Self {
        value: F::ONE,
        eps1: F::ZERO,
        eps2: F::ZERO,
        eps12: F::ZERO,
    };

    #[inline]
    fn is_one(&self) -> bool {
        self.value.is_one() && self.eps1.is_zero() && self.eps2.is_zero() && self.eps12.is_zero()
    }
}

impl<F: Add<Output = F>> Add for HyperDual<F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(
            self.value + rhs.value,
            self.eps1 + rhs.eps1,
            self.eps2 + rhs.eps2,
            self.eps12 + rhs.eps12,
        )
    }
}

impl<F: Sub<Output = F>> Sub for HyperDual<F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(
            self.value - rhs.value,
            self.eps1 - rhs.eps1,
            self.eps2 - rhs.eps2,
            self.eps12 - rhs.eps12,
        )
    }
}

impl<F: Neg<Output = F>> Neg for HyperDual<F> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.value, -self.eps1, -self.eps2, -self.eps12)
    }
}

impl<F: Float> Mul for HyperDual<F> {
    type Output = Self;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn mul(self, rhs: Self) -> Self {
        let value = self.value * rhs.value;
        let eps1 = self.eps1.mul_add(rhs.value, self.value * rhs.eps1);
        let eps2 = self.eps2.mul_add(rhs.value, self.value * rhs.eps2);
        let eps12 = self.eps12.mul_add(
            rhs.value,
            self.eps1.mul_add(
                rhs.eps2,
                self.eps2.mul_add(rhs.eps1, self.value * rhs.eps12),
            ),
        );

        Self::new(value, eps1, eps2, eps12)
    }
}

impl<F: Float> Div for HyperDual<F> {
    type Output = Self;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: Self) -> Self {
        let inv = F::ONE / rhs.value;

        if inv.is_normal() {
            let value = self.value * inv;
            let u1 = rhs.eps1 * inv;
            let u2 = rhs.eps2 * inv;
            let u12 = rhs.eps12 * inv;

            let eps1 = (-value).mul_add(u1, self.eps1 * inv);
            let eps2 = (-value).mul_add(u2, self.eps2 * inv);
            let eps12 = (-eps1).mul_add(
                u2,
                (-eps2).mul_add(u1, (-value).mul_add(u12, self.eps12 * inv)),
            );

            return Self::new(value, eps1, eps2, eps12);
        }

        let value = self.value / rhs.value;
        let u1 = rhs.eps1 / rhs.value;
        let u2 = rhs.eps2 / rhs.value;
        let u12 = rhs.eps12 / rhs.value;

        let eps1 = (-value).mul_add(u1, self.eps1 / rhs.value);
        let eps2 = (-value).mul_add(u2, self.eps2 / rhs.value);
        let eps12 = (-eps1).mul_add(
            u2,
            (-eps2).mul_add(u1, (-value).mul_add(u12, self.eps12 / rhs.value)),
        );

        Self::new(value, eps1, eps2, eps12)
    }
}

impl<F: AddAssign> AddAssign for HyperDual<F> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.value += rhs.value;
        self.eps1 += rhs.eps1;
        self.eps2 += rhs.eps2;
        self.eps12 += rhs.eps12;
    }
}

impl<F: SubAssign> SubAssign for HyperDual<F> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.value -= rhs.value;
        self.eps1 -= rhs.eps1;
        self.eps2 -= rhs.eps2;
        self.eps12 -= rhs.eps12;
    }
}

impl<F: Float> MulAssign for HyperDual<F> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<F: Float> DivAssign for HyperDual<F> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<F: Float> Add<F> for HyperDual<F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: F) -> Self {
        Self {
            value: self.value + rhs,
            ..self
        }
    }
}

impl<F: Float> Sub<F> for HyperDual<F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: F) -> Self {
        Self {
            value: self.value - rhs,
            ..self
        }
    }
}

impl<F: Float> Mul<F> for HyperDual<F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: F) -> Self {
        self.scale_scalar(rhs)
    }
}

impl<F: Float> Div<F> for HyperDual<F> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: F) -> Self {
        self.div_scalar(rhs)
    }
}

impl<F: Float> AddAssign<F> for HyperDual<F> {
    #[inline]
    fn add_assign(&mut self, rhs: F) {
        self.value += rhs;
    }
}

impl<F: Float> SubAssign<F> for HyperDual<F> {
    #[inline]
    fn sub_assign(&mut self, rhs: F) {
        self.value -= rhs;
    }
}

impl<F: Float> MulAssign<F> for HyperDual<F> {
    #[inline]
    fn mul_assign(&mut self, rhs: F) {
        *self = self.scale_scalar(rhs);
    }
}

impl<F: Float> DivAssign<F> for HyperDual<F> {
    #[inline]
    fn div_assign(&mut self, rhs: F) {
        *self = self.div_scalar(rhs);
    }
}

macro_rules! impl_left_scalar_ops {
    ($($scalar:ty),+ $(,)?) => {
        $(
            impl Add<HyperDual<$scalar>> for $scalar {
                type Output = HyperDual<$scalar>;

                #[inline]
                fn add(self, rhs: HyperDual<$scalar>) -> HyperDual<$scalar> {
                    HyperDual {
                        value: self + rhs.value,
                        ..rhs
                    }
                }
            }

            impl Sub<HyperDual<$scalar>> for $scalar {
                type Output = HyperDual<$scalar>;

                #[inline]
                fn sub(self, rhs: HyperDual<$scalar>) -> HyperDual<$scalar> {
                    let neg = -rhs;

                    HyperDual {
                        value: self - rhs.value,
                        ..neg
                    }
                }
            }

            impl Mul<HyperDual<$scalar>> for $scalar {
                type Output = HyperDual<$scalar>;

                #[inline]
                fn mul(self, rhs: HyperDual<$scalar>) -> HyperDual<$scalar> {
                    rhs.scale_scalar(self)
                }
            }

            impl Div<HyperDual<$scalar>> for $scalar {
                type Output = HyperDual<$scalar>;

                #[inline]
                fn div(self, rhs: HyperDual<$scalar>) -> HyperDual<$scalar> {
                    rhs.left_div_scalar(self)
                }
            }
        )+
    };
}

impl_left_scalar_ops!(f32, f64);

impl<F: Float> Field for HyperDual<F> {}

impl<F: Copy> Conjugate for HyperDual<F> {
    #[inline]
    fn conj(self) -> Self {
        self
    }
}

impl<F: Float> Magnitude for HyperDual<F> {
    type Real = F;

    #[inline]
    fn abs(self) -> F {
        Magnitude::abs(self.value)
    }

    #[inline]
    fn abs_sq(self) -> F {
        self.value * self.value
    }
}

impl<F: Float> Arithmetic for HyperDual<F> {
    #[inline]
    fn is_finite(self) -> bool {
        HyperDual::is_finite(self)
    }

    #[inline]
    fn from_real(re: F) -> Self {
        Self::constant(re)
    }

    #[inline]
    fn real(self) -> F {
        self.value
    }

    #[inline]
    fn imag(self) -> F {
        F::ZERO
    }

    #[inline]
    fn scale(self, s: F) -> Self {
        self.scale_scalar(s)
    }

    #[inline]
    fn scale_ratio(self, factor: F, divisor: F) -> Self {
        Self::new(
            self.value.scale_ratio(factor, divisor),
            self.eps1.scale_ratio(factor, divisor),
            self.eps2.scale_ratio(factor, divisor),
            self.eps12.scale_ratio(factor, divisor),
        )
    }

    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        HyperDual::mul_add(self, a, b)
    }
}

impl<F: Float> HyperDual<F> {
    #[inline]
    fn scale_scalar(self, rhs: F) -> Self {
        Self::new(
            self.value * rhs,
            self.eps1 * rhs,
            self.eps2 * rhs,
            self.eps12 * rhs,
        )
    }

    #[inline]
    fn div_scalar(self, rhs: F) -> Self {
        let inv = F::ONE / rhs;

        if inv.is_normal() {
            return Self::new(
                self.value * inv,
                self.eps1 * inv,
                self.eps2 * inv,
                self.eps12 * inv,
            );
        }

        Self::new(
            self.value / rhs,
            self.eps1 / rhs,
            self.eps2 / rhs,
            self.eps12 / rhs,
        )
    }

    #[inline]
    fn left_div_scalar(self, lhs: F) -> Self {
        let inv = F::ONE / self.value;
        let two = F::from_f64(2.0);

        if inv.is_normal() {
            let value = lhs * inv;
            let u1 = self.eps1 * inv;
            let u2 = self.eps2 * inv;
            let u12 = self.eps12 * inv;

            let eps1 = -value * u1;
            let eps2 = -value * u2;
            let eps12 = value * (two * u1).mul_add(u2, -u12);

            return Self::new(value, eps1, eps2, eps12);
        }

        let value = lhs / self.value;
        let u1 = self.eps1 / self.value;
        let u2 = self.eps2 / self.value;
        let u12 = self.eps12 / self.value;

        let eps1 = -value * u1;
        let eps2 = -value * u2;
        let eps12 = value * (two * u1).mul_add(u2, -u12);

        Self::new(value, eps1, eps2, eps12)
    }

    /// Apply the univariate second-order chain rule for `g(self)` given
    /// `(g(u0), g'(u0), g''(u0))`.
    #[inline]
    fn chain2(self, value: F, d1: F, d2: F) -> Self {
        Self::new(
            value,
            d1 * self.eps1,
            d1 * self.eps2,
            d1.mul_add(self.eps12, d2 * (self.eps1 * self.eps2)),
        )
    }

    /// Return `true` if all four components are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.value.is_finite()
            && self.eps1.is_finite()
            && self.eps2.is_finite()
            && self.eps12.is_finite()
    }

    /// Absolute value `|self|`, applying the primal sign to all derivative components.
    #[inline]
    pub fn abs(self) -> Self {
        let s = self.value.signum();

        Self::new(
            Magnitude::abs(self.value),
            self.eps1 * s,
            self.eps2 * s,
            self.eps12 * s,
        )
    }

    /// Square `self * self` with exact first and second derivatives.
    #[inline]
    pub fn square(self) -> Self {
        let two = F::from_f64(2.0);
        let value = self.value * self.value;
        let eps1 = two * self.value * self.eps1;
        let eps2 = two * self.value * self.eps2;
        let eps12 = two * self.value.mul_add(self.eps12, self.eps1 * self.eps2);

        Self::new(value, eps1, eps2, eps12)
    }

    /// Multiplicative reciprocal `1 / self`.
    #[inline]
    pub fn recip(self) -> Self {
        let inv = F::ONE / self.value;
        let two = F::from_f64(2.0);

        if inv.is_normal() {
            let u1 = self.eps1 * inv;
            let u2 = self.eps2 * inv;
            let u12 = self.eps12 * inv;

            return Self::new(
                inv,
                -inv * u1,
                -inv * u2,
                inv * (two * u1).mul_add(u2, -u12),
            );
        }

        let u1 = self.eps1 / self.value;
        let u2 = self.eps2 / self.value;
        let u12 = self.eps12 / self.value;

        Self::new(
            inv,
            -inv * u1,
            -inv * u2,
            inv * (two * u1).mul_add(u2, -u12),
        )
    }

    /// Fused multiply-add `self * a + b` with exact first- and second-order rules.
    #[inline]
    pub fn mul_add(self, a: Self, b: Self) -> Self {
        let value = self.value.mul_add(a.value, b.value);
        let eps1 = self
            .eps1
            .mul_add(a.value, self.value.mul_add(a.eps1, b.eps1));
        let eps2 = self
            .eps2
            .mul_add(a.value, self.value.mul_add(a.eps2, b.eps2));
        let eps12 = self.eps12.mul_add(
            a.value,
            self.eps1.mul_add(
                a.eps2,
                self.eps2
                    .mul_add(a.eps1, self.value.mul_add(a.eps12, b.eps12)),
            ),
        );

        Self::new(value, eps1, eps2, eps12)
    }

    /// Principal square root `sqrt(self)`.
    #[inline]
    pub fn sqrt(self) -> Self {
        let r = self.value.sqrt();
        let inv_r = F::ONE / r;

        if inv_r.is_normal() {
            let half = F::from_f64(0.5);
            let d1 = half * inv_r;
            let d2 = -(d1 * inv_r) * d1;

            return self.chain2(r, d1, d2);
        }

        let d1 = F::ONE / (r + r);
        let d2 = -d1 / (self.value + self.value);

        self.chain2(r, d1, d2)
    }

    /// Real cube root `cbrt(self)`.
    #[inline]
    pub fn cbrt(self) -> Self {
        let r = self.value.cbrt();
        let three = F::from_f64(3.0);
        let d1 = F::ONE / (three * r * r);
        let d2 = -(F::from_f64(2.0) / three) * (d1 / self.value);

        self.chain2(r, d1, d2)
    }

    /// Integer power `self^exp`.
    #[inline]
    pub fn powi(self, exp: i32) -> Self {
        match exp {
            0 => return Self::ONE,
            1 => return self,
            2 => return self.square(),
            -1 => return self.recip(),
            3 => {
                let x2 = self.value * self.value;
                return self.chain2(
                    x2 * self.value,
                    F::from_f64(3.0) * x2,
                    F::from_f64(6.0) * self.value,
                );
            }
            4 => {
                let x2 = self.value * self.value;
                return self.chain2(
                    x2 * x2,
                    F::from_f64(4.0) * (x2 * self.value),
                    F::from_f64(12.0) * x2,
                );
            }
            _ => {}
        }

        let val = Elementary::powi(self.value, exp);
        let ef = F::from_f64(f64::from(exp));
        let ef_m1 = F::from_f64(f64::from(exp) - 1.0);
        let inv = F::ONE / self.value;

        if val.is_normal() && inv.is_normal() {
            let p_m1 = val * inv;
            let p_m2 = p_m1 * inv;
            let d1 = ef * p_m1;
            let d2 = (ef * ef_m1) * p_m2;

            return self.chain2(val, d1, d2);
        }

        if exp > 2 {
            let p_m2 = Elementary::powi(self.value, exp - 2);
            let p_m1 = p_m2 * self.value;
            let d1 = ef * p_m1;
            let d2 = (ef * ef_m1) * p_m2;

            return self.chain2(val, d1, d2);
        }

        let d1 = match exp.checked_sub(1) {
            Some(prev) => ef * Elementary::powi(self.value, prev),
            None => ef * (val / self.value),
        };
        let d2 = match exp.checked_sub(2) {
            Some(prev2) => ef * ef_m1 * Elementary::powi(self.value, prev2),
            None => ef_m1 * (d1 / self.value),
        };

        self.chain2(val, d1, d2)
    }

    /// Real power `self^exp` for a constant real exponent.
    #[inline]
    pub fn powf_real(self, exp: F) -> Self {
        if exp == F::ZERO {
            return Self::constant(Elementary::powf(self.value, exp));
        }

        if exp == F::ONE {
            return self;
        }

        if exp == -F::ONE {
            return self.recip();
        }

        let two = F::from_f64(2.0);

        if exp == two {
            return self.square();
        }

        let val = Elementary::powf(self.value, exp);
        let inv = F::ONE / self.value;

        if val.is_normal() && inv.is_normal() {
            let p_m1 = val * inv;
            let p_m2 = p_m1 * inv;
            let d1 = exp * p_m1;
            let d2 = (exp * (exp - F::ONE)) * p_m2;

            return self.chain2(val, d1, d2);
        }

        let d1 = exp * Elementary::powf(self.value, exp - F::ONE);
        let d2 = exp * (exp - F::ONE) * Elementary::powf(self.value, exp - two);

        self.chain2(val, d1, d2)
    }

    /// General power `self^exp`, differentiating through both base and exponent.
    #[inline]
    pub fn powf(self, exp: Self) -> Self {
        if exp.eps1 == F::ZERO && exp.eps2 == F::ZERO && exp.eps12 == F::ZERO {
            return self.powf_real(exp.value);
        }

        let val = Elementary::powf(self.value, exp.value);
        let ln_u = self.value.ln();
        let inv = F::ONE / self.value;

        let (u1, u2, u12) = if inv.is_normal() {
            let u1 = self.eps1 * inv;
            let u2 = self.eps2 * inv;
            let u12 = (-u1).mul_add(u2, self.eps12 * inv);

            (u1, u2, u12)
        } else {
            let u1 = self.eps1 / self.value;
            let u2 = self.eps2 / self.value;
            let u12 = (-u1).mul_add(u2, self.eps12 / self.value);

            (u1, u2, u12)
        };

        let w1 = exp.eps1.mul_add(ln_u, exp.value * u1);
        let w2 = exp.eps2.mul_add(ln_u, exp.value * u2);
        let w12 = exp.eps12.mul_add(
            ln_u,
            exp.eps1.mul_add(u2, exp.eps2.mul_add(u1, exp.value * u12)),
        );

        Self::new(val, val * w1, val * w2, val * w1.mul_add(w2, w12))
    }

    /// Natural exponential `e^self`.
    #[inline]
    pub fn exp(self) -> Self {
        let e = self.value.exp();

        self.chain2(e, e, e)
    }

    /// Base-two exponential `2^self`.
    #[inline]
    pub fn exp2(self) -> Self {
        let e = self.value.exp2();
        let d1 = e * F::LN_2;
        let d2 = d1 * F::LN_2;

        self.chain2(e, d1, d2)
    }

    /// `exp(self) - 1`, preserving accuracy near zero.
    #[inline]
    pub fn exp_m1(self) -> Self {
        let e = self.value.exp();

        self.chain2(self.value.exp_m1(), e, e)
    }

    #[inline]
    fn ln_derivatives(self, denom: F) -> (F, F, F) {
        let inv = F::ONE / denom;

        if inv.is_normal() {
            let u1 = self.eps1 * inv;
            let u2 = self.eps2 * inv;
            let eps12 = (-u1).mul_add(u2, self.eps12 * inv);

            return (u1, u2, eps12);
        }

        let u1 = self.eps1 / denom;
        let u2 = self.eps2 / denom;
        let eps12 = (-u1).mul_add(u2, self.eps12 / denom);

        (u1, u2, eps12)
    }

    /// Natural logarithm `ln(self)`.
    #[inline]
    pub fn ln(self) -> Self {
        let (u1, u2, eps12) = self.ln_derivatives(self.value);

        Self::new(self.value.ln(), u1, u2, eps12)
    }

    /// `ln(1 + self)`, preserving accuracy near zero.
    #[inline]
    pub fn ln_1p(self) -> Self {
        let (u1, u2, eps12) = self.ln_derivatives(F::ONE + self.value);

        Self::new(self.value.ln_1p(), u1, u2, eps12)
    }

    /// Logarithm in an arbitrary positive real `base`.
    #[inline]
    pub fn log(self, base: F) -> Self {
        let ln_b = base.ln();
        let (u1, u2, eps12) = self.ln_derivatives(self.value);
        let inv_ln_b = F::ONE / ln_b;

        if inv_ln_b.is_normal() {
            return Self::new(
                self.value.log(base),
                u1 * inv_ln_b,
                u2 * inv_ln_b,
                eps12 * inv_ln_b,
            );
        }

        Self::new(self.value.log(base), u1 / ln_b, u2 / ln_b, eps12 / ln_b)
    }

    /// Base-two logarithm `log2(self)`.
    #[inline]
    pub fn log2(self) -> Self {
        let (u1, u2, eps12) = self.ln_derivatives(self.value);

        Self::new(
            self.value.log2(),
            u1 * F::LOG2_E,
            u2 * F::LOG2_E,
            eps12 * F::LOG2_E,
        )
    }

    /// Base-ten logarithm `log10(self)`.
    #[inline]
    pub fn log10(self) -> Self {
        let (u1, u2, eps12) = self.ln_derivatives(self.value);

        Self::new(
            self.value.log10(),
            u1 * F::LOG10_E,
            u2 * F::LOG10_E,
            eps12 * F::LOG10_E,
        )
    }

    /// Sine and cosine of an angle in radians, sharing one trig evaluation.
    #[inline]
    pub fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.value.sin_cos();

        (self.chain2(s, c, -s), self.chain2(c, -s, -c))
    }

    /// Sine of an angle in radians.
    #[inline]
    pub fn sin(self) -> Self {
        let (s, c) = self.value.sin_cos();

        self.chain2(s, c, -s)
    }

    /// Cosine of an angle in radians.
    #[inline]
    pub fn cos(self) -> Self {
        let (s, c) = self.value.sin_cos();

        self.chain2(c, -s, -c)
    }

    /// Tangent of an angle in radians.
    #[inline]
    pub fn tan(self) -> Self {
        let (s, c) = self.value.sin_cos();
        let inv_c = F::ONE / c;
        let two = F::from_f64(2.0);

        if inv_c.is_normal() {
            let t = s * inv_c;
            let u1 = self.eps1 * inv_c;
            let u2 = self.eps2 * inv_c;
            let eps12 = (two * t).mul_add(u1 * u2, (self.eps12 * inv_c) * inv_c);

            return Self::new(t, u1 * inv_c, u2 * inv_c, eps12);
        }

        let t = s / c;
        let u1 = self.eps1 / c;
        let u2 = self.eps2 / c;
        let eps12 = (two * t).mul_add(u1 * u2, (self.eps12 / c) / c);

        Self::new(t, u1 / c, u2 / c, eps12)
    }

    /// Principal inverse sine in radians.
    #[inline]
    pub fn asin(self) -> Self {
        let u = (F::ONE - self.value) * (F::ONE + self.value);
        let s = u.sqrt();
        let inv_s = F::ONE / s;

        if inv_s.is_normal() {
            let inv_u = inv_s * inv_s;

            if inv_u.is_normal() {
                let d2 = (self.value * inv_u) * inv_s;
                return self.chain2(self.value.asin(), inv_s, d2);
            }
        }

        let d1 = F::ONE / s;
        let d2 = (self.value / u) / s;

        self.chain2(self.value.asin(), d1, d2)
    }

    /// Principal inverse cosine in radians.
    #[inline]
    pub fn acos(self) -> Self {
        let u = (F::ONE - self.value) * (F::ONE + self.value);
        let s = u.sqrt();
        let inv_s = F::ONE / s;

        if inv_s.is_normal() {
            let inv_u = inv_s * inv_s;

            if inv_u.is_normal() {
                let d2 = -(self.value * inv_u) * inv_s;
                return self.chain2(self.value.acos(), -inv_s, d2);
            }
        }

        let d1 = -F::ONE / s;
        let d2 = -(self.value / u) / s;

        self.chain2(self.value.acos(), d1, d2)
    }

    /// Principal inverse tangent in radians.
    #[inline]
    pub fn atan(self) -> Self {
        let denom = self.value.mul_add(self.value, F::ONE);
        let inv = F::ONE / denom;
        let neg_two_x = -(F::from_f64(2.0) * self.value);

        if inv.is_normal() {
            let e1 = self.eps1 * inv;
            let e2 = self.eps2 * inv;
            let eps12 = (neg_two_x * e1).mul_add(e2, self.eps12 * inv);

            return Self::new(self.value.atan(), e1, e2, eps12);
        }

        let h = F::ONE.hypot(self.value);
        let e1 = (self.eps1 / h) / h;
        let e2 = (self.eps2 / h) / h;
        let eps12 = (neg_two_x * e1).mul_add(e2, (self.eps12 / h) / h);

        Self::new(self.value.atan(), e1, e2, eps12)
    }

    /// Four-quadrant inverse tangent `atan2(self, x)` in radians.
    #[inline]
    pub fn atan2(self, x: Self) -> Self {
        let r = x.value.hypot(self.value);
        let inv_r = F::ONE / r;

        if inv_r.is_normal() {
            let xn = x.value * inv_r;
            let yn = self.value * inv_r;

            let t1 = xn.mul_add(self.eps1, -(yn * x.eps1)) * inv_r;
            let t2 = xn.mul_add(self.eps2, -(yn * x.eps2)) * inv_r;
            let rho1 = xn.mul_add(x.eps1, yn * self.eps1) * inv_r;
            let rho2 = xn.mul_add(x.eps2, yn * self.eps2) * inv_r;
            let eps12 = (-rho1).mul_add(
                t2,
                (-rho2).mul_add(t1, xn.mul_add(self.eps12, -(yn * x.eps12)) * inv_r),
            );

            return Self::new(self.value.atan2(x.value), t1, t2, eps12);
        }

        let xn = x.value / r;
        let yn = self.value / r;

        let t1 = xn.mul_add(self.eps1, -(yn * x.eps1)) / r;
        let t2 = xn.mul_add(self.eps2, -(yn * x.eps2)) / r;
        let rho1 = xn.mul_add(x.eps1, yn * self.eps1) / r;
        let rho2 = xn.mul_add(x.eps2, yn * self.eps2) / r;
        let eps12 = (-rho1).mul_add(
            t2,
            (-rho2).mul_add(t1, xn.mul_add(self.eps12, -(yn * x.eps12)) / r),
        );

        Self::new(self.value.atan2(x.value), t1, t2, eps12)
    }

    /// Hyperbolic sine and cosine.
    #[inline]
    pub fn sinh_cosh(self) -> (Self, Self) {
        let (s, c) = self.value.sinh_cosh();

        (self.chain2(s, c, s), self.chain2(c, s, c))
    }

    /// Hyperbolic sine.
    #[inline]
    pub fn sinh(self) -> Self {
        let (s, c) = self.value.sinh_cosh();

        self.chain2(s, c, s)
    }

    /// Hyperbolic cosine.
    #[inline]
    pub fn cosh(self) -> Self {
        let (s, c) = self.value.sinh_cosh();

        self.chain2(c, s, c)
    }

    /// Hyperbolic tangent.
    #[inline]
    pub fn tanh(self) -> Self {
        let (s, c) = self.value.sinh_cosh();
        let inv_c = F::ONE / c;
        let two = F::from_f64(2.0);

        if inv_c.is_normal() {
            let t = s * inv_c;
            let u1 = self.eps1 * inv_c;
            let u2 = self.eps2 * inv_c;
            let eps12 = (-(two * t)).mul_add(u1 * u2, (self.eps12 * inv_c) * inv_c);

            return Self::new(t, u1 * inv_c, u2 * inv_c, eps12);
        }

        let t = self.value.tanh();
        let u1 = self.eps1 / c;
        let u2 = self.eps2 / c;
        let eps12 = (-(two * t)).mul_add(u1 * u2, (self.eps12 / c) / c);

        Self::new(t, u1 / c, u2 / c, eps12)
    }

    /// Inverse hyperbolic sine.
    #[inline]
    pub fn asinh(self) -> Self {
        let h = F::ONE.hypot(self.value);
        let inv_h = F::ONE / h;

        if inv_h.is_normal() {
            let e1 = self.eps1 * inv_h;
            let e2 = self.eps2 * inv_h;
            let eps12 = (-(self.value * inv_h)).mul_add(e1 * e2, self.eps12 * inv_h);

            return Self::new(self.value.asinh(), e1, e2, eps12);
        }

        let e1 = self.eps1 / h;
        let e2 = self.eps2 / h;
        let eps12 = (-(self.value / h)).mul_add(e1 * e2, self.eps12 / h);

        Self::new(self.value.asinh(), e1, e2, eps12)
    }

    /// Inverse hyperbolic cosine.
    #[inline]
    pub fn acosh(self) -> Self {
        let s = (self.value - F::ONE).sqrt() * (self.value + F::ONE).sqrt();
        let inv_s = F::ONE / s;

        if inv_s.is_normal() {
            let e1 = self.eps1 * inv_s;
            let e2 = self.eps2 * inv_s;
            let eps12 = (-(self.value * inv_s)).mul_add(e1 * e2, self.eps12 * inv_s);

            return Self::new(self.value.acosh(), e1, e2, eps12);
        }

        let e1 = self.eps1 / s;
        let e2 = self.eps2 / s;
        let eps12 = (-(self.value / s)).mul_add(e1 * e2, self.eps12 / s);

        Self::new(self.value.acosh(), e1, e2, eps12)
    }

    /// Inverse hyperbolic tangent.
    #[inline]
    pub fn atanh(self) -> Self {
        let u = (F::ONE - self.value) * (F::ONE + self.value);
        let inv_u = F::ONE / u;
        let two_x = F::from_f64(2.0) * self.value;

        if inv_u.is_normal() {
            let e1 = self.eps1 * inv_u;
            let e2 = self.eps2 * inv_u;
            let eps12 = (two_x * e1).mul_add(e2, self.eps12 * inv_u);

            return Self::new(self.value.atanh(), e1, e2, eps12);
        }

        let e1 = self.eps1 / u;
        let e2 = self.eps2 / u;
        let eps12 = (two_x * e1).mul_add(e2, self.eps12 / u);

        Self::new(self.value.atanh(), e1, e2, eps12)
    }

    /// Euclidean norm `sqrt(self^2 + other^2)` without intermediate overflow.
    #[inline]
    pub fn hypot(self, other: Self) -> Self {
        let r = self.value.hypot(other.value);

        if r == F::ZERO {
            if self.eps1 == F::ZERO
                && self.eps2 == F::ZERO
                && self.eps12 == F::ZERO
                && other.eps1 == F::ZERO
                && other.eps2 == F::ZERO
                && other.eps12 == F::ZERO
            {
                return Self::ZERO;
            }

            return Self::new(F::ZERO, F::NAN, F::NAN, F::NAN);
        }

        let inv_r = F::ONE / r;

        if inv_r.is_normal() {
            let xn = self.value * inv_r;
            let yn = other.value * inv_r;

            let r1 = xn.mul_add(self.eps1, yn * other.eps1);
            let r2 = xn.mul_add(self.eps2, yn * other.eps2);
            let p1 = xn.mul_add(other.eps1, -(yn * self.eps1));
            let p2 = xn.mul_add(other.eps2, -(yn * self.eps2));
            let r12 = p1.mul_add(p2 * inv_r, xn.mul_add(self.eps12, yn * other.eps12));

            return Self::new(r, r1, r2, r12);
        }

        let xn = self.value / r;
        let yn = other.value / r;

        let r1 = xn.mul_add(self.eps1, yn * other.eps1);
        let r2 = xn.mul_add(self.eps2, yn * other.eps2);
        let p1 = xn.mul_add(other.eps1, -(yn * self.eps1));
        let p2 = xn.mul_add(other.eps2, -(yn * self.eps2));
        let r12 = p1.mul_add(p2 / r, xn.mul_add(self.eps12, yn * other.eps12));

        Self::new(r, r1, r2, r12)
    }
}

impl<F: Float> Elementary for HyperDual<F> {
    #[inline]
    fn sin(self) -> Self {
        HyperDual::sin(self)
    }

    #[inline]
    fn cos(self) -> Self {
        HyperDual::cos(self)
    }

    #[inline]
    fn tan(self) -> Self {
        HyperDual::tan(self)
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        HyperDual::sin_cos(self)
    }

    #[inline]
    fn asin(self) -> Self {
        HyperDual::asin(self)
    }

    #[inline]
    fn acos(self) -> Self {
        HyperDual::acos(self)
    }

    #[inline]
    fn atan(self) -> Self {
        HyperDual::atan(self)
    }

    #[inline]
    fn sinh(self) -> Self {
        HyperDual::sinh(self)
    }

    #[inline]
    fn cosh(self) -> Self {
        HyperDual::cosh(self)
    }

    #[inline]
    fn sinh_cosh(self) -> (Self, Self) {
        HyperDual::sinh_cosh(self)
    }

    #[inline]
    fn tanh(self) -> Self {
        HyperDual::tanh(self)
    }

    #[inline]
    fn asinh(self) -> Self {
        HyperDual::asinh(self)
    }

    #[inline]
    fn acosh(self) -> Self {
        HyperDual::acosh(self)
    }

    #[inline]
    fn atanh(self) -> Self {
        HyperDual::atanh(self)
    }

    #[inline]
    fn recip(self) -> Self {
        HyperDual::recip(self)
    }

    #[inline]
    fn powi(self, exponent: i32) -> Self {
        HyperDual::powi(self, exponent)
    }

    #[inline]
    fn powf(self, exponent: Self::Real) -> Self {
        HyperDual::powf_real(self, exponent)
    }

    #[inline]
    fn exp(self) -> Self {
        HyperDual::exp(self)
    }

    #[inline]
    fn exp2(self) -> Self {
        HyperDual::exp2(self)
    }

    #[inline]
    fn exp_m1(self) -> Self {
        HyperDual::exp_m1(self)
    }

    #[inline]
    fn ln(self) -> Self {
        HyperDual::ln(self)
    }

    #[inline]
    fn ln_1p(self) -> Self {
        HyperDual::ln_1p(self)
    }

    #[inline]
    fn log(self, base: Self::Real) -> Self {
        HyperDual::log(self, base)
    }

    #[inline]
    fn log2(self) -> Self {
        HyperDual::log2(self)
    }

    #[inline]
    fn log10(self) -> Self {
        HyperDual::log10(self)
    }

    #[inline]
    fn sqrt(self) -> Self {
        HyperDual::sqrt(self)
    }

    #[inline]
    fn cbrt(self) -> Self {
        HyperDual::cbrt(self)
    }
}

#[inline]
fn check_hd<F: Float>(value: HyperDual<F>) -> Result<HyperDual<F>, Error> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::NonFinite)
    }
}

macro_rules! impl_checked_hyper_dual {
    ($scalar:ty) => {
        impl CheckedBranch for HyperDual<$scalar> {
            fn try_abs(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if self.value == 0.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_hd(self.abs())
            }

            fn try_min(self, other: Self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                let _ = check_hd(other)?;

                if self.value == other.value {
                    return Err(Error::Nondifferentiable);
                }

                Ok(if self.value < other.value {
                    self
                } else {
                    other
                })
            }

            fn try_max(self, other: Self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                let _ = check_hd(other)?;

                if self.value == other.value {
                    return Err(Error::Nondifferentiable);
                }

                Ok(if self.value > other.value {
                    self
                } else {
                    other
                })
            }

            fn try_clamp(self, lower: Self, upper: Self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                let _ = check_hd(lower)?;
                let _ = check_hd(upper)?;

                if lower.value > upper.value {
                    return Err(Error::OutsideDomain);
                }

                if lower.value == upper.value
                    || self.value == lower.value
                    || self.value == upper.value
                {
                    return Err(Error::Nondifferentiable);
                }

                Ok(if self.value < lower.value {
                    lower
                } else if self.value > upper.value {
                    upper
                } else {
                    self
                })
            }
        }

        impl SquareRoot for HyperDual<$scalar> {
            type Output = Self;

            fn try_sqrt(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if self.value < 0.0 {
                    return Err(Error::OutsideDomain);
                }

                if self.value == 0.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_hd(self.sqrt())
            }
        }

        impl RealFunctions for HyperDual<$scalar> {
            fn try_exp(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.exp())
            }

            fn try_exp2(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.exp2())
            }

            fn try_exp_m1(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.exp_m1())
            }

            fn try_ln(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if self.value <= 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_hd(self.ln())
            }

            fn try_ln_1p(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if self.value <= -1.0 {
                    return Err(Error::OutsideDomain);
                }

                check_hd(self.ln_1p())
            }

            fn try_log2(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if self.value <= 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_hd(self.log2())
            }

            fn try_log10(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if self.value <= 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_hd(self.log10())
            }

            fn try_cbrt(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if self.value == 0.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_hd(self.cbrt())
            }

            fn try_powi(self, exponent: i32) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if exponent < 0 && self.value == 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_hd(self.powi(exponent))
            }

            fn try_powf(self, exponent: Self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                let _ = check_hd(exponent)?;

                if self.value < 0.0 || (self.value == 0.0 && exponent.value < 0.0) {
                    return Err(Error::OutsideDomain);
                }

                if self.value == 0.0 {
                    let const_exp =
                        exponent.eps1 == 0.0 && exponent.eps2 == 0.0 && exponent.eps12 == 0.0;

                    if !const_exp
                        || (exponent.value < 2.0 && exponent.value != 0.0 && exponent.value != 1.0)
                    {
                        return Err(Error::Nondifferentiable);
                    }
                }

                check_hd(self.powf(exponent))
            }

            fn try_sin(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.sin())
            }

            fn try_cos(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.cos())
            }

            fn try_tan(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if Elementary::cos(self.value) == 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_hd(self.tan())
            }

            fn try_asin(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                let mag = Magnitude::abs(self.value);

                if mag > 1.0 {
                    return Err(Error::OutsideDomain);
                }

                if mag == 1.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_hd(self.asin())
            }

            fn try_acos(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                let mag = Magnitude::abs(self.value);

                if mag > 1.0 {
                    return Err(Error::OutsideDomain);
                }

                if mag == 1.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_hd(self.acos())
            }

            fn try_atan(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.atan())
            }

            fn try_sinh(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.sinh())
            }

            fn try_cosh(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.cosh())
            }

            fn try_tanh(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.tanh())
            }

            fn try_asinh(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.asinh())
            }

            fn try_acosh(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if self.value < 1.0 {
                    return Err(Error::OutsideDomain);
                }

                if self.value == 1.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_hd(self.acosh())
            }

            fn try_atanh(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if Magnitude::abs(self.value) >= 1.0 {
                    return Err(Error::OutsideDomain);
                }

                check_hd(self.atanh())
            }
        }
    };
}

impl_checked_hyper_dual!(f32);
impl_checked_hyper_dual!(f64);

/// Primal value together with its exact first and second derivatives for a
/// univariate typed physical mapping `X -> Y`.
#[must_use]
pub struct SecondDerivative<X: Coordinate, Y: Coordinate<Scalar = X::Scalar>> {
    /// Model output `f(x)` at the evaluation point.
    pub value: Y,
    /// First derivative `df / dx` in canonical SI coordinates (`Y_si / X_si`).
    pub first_si: X::Scalar,
    /// Second derivative `d²f / dx²` in canonical SI coordinates (`Y_si / X_si²`).
    pub second_si: X::Scalar,
    _input: PhantomData<fn(X) -> X>,
}

impl<X: Coordinate, Y: Coordinate<Scalar = X::Scalar>> Clone for SecondDerivative<X, Y> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<X: Coordinate, Y: Coordinate<Scalar = X::Scalar>> Copy for SecondDerivative<X, Y> {}

impl<X: Coordinate, Y: Coordinate<Scalar = X::Scalar> + PartialEq> PartialEq
    for SecondDerivative<X, Y>
{
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
            && self.first_si == other.first_si
            && self.second_si == other.second_si
    }
}

impl<X: Coordinate, Y: Coordinate<Scalar = X::Scalar> + fmt::Debug> fmt::Debug
    for SecondDerivative<X, Y>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecondDerivative")
            .field("value", &self.value)
            .field("first_si", &self.first_si)
            .field("second_si", &self.second_si)
            .finish()
    }
}

impl<X: Coordinate, Y: Coordinate<Scalar = X::Scalar>> SecondDerivative<X, Y> {
    /// Primal output value `f(x)`.
    #[inline]
    #[must_use]
    pub fn value(&self) -> Y {
        self.value
    }

    /// First derivative `df / dx` in canonical SI coordinates.
    #[inline]
    #[must_use]
    pub fn first_si(&self) -> X::Scalar {
        self.first_si
    }

    /// Second derivative `d²f / dx²` in canonical SI coordinates.
    #[inline]
    #[must_use]
    pub fn second_si(&self) -> X::Scalar {
        self.second_si
    }

    /// Typed first derivative `df / dx`, using the registered quotient kind `Y / X`.
    #[inline]
    #[must_use]
    pub fn first<D>(&self) -> D
    where
        Y: Div<X, Output = D>,
        D: Coordinate<Scalar = X::Scalar>,
    {
        D::from_si(self.first_si)
    }

    /// Typed second derivative `d²f / dx²`, using the registered quotient kinds `(Y / X) / X`.
    #[inline]
    #[must_use]
    pub fn second<D1, D2>(&self) -> D2
    where
        Y: Div<X, Output = D1>,
        D1: Div<X, Output = D2>,
        D2: Coordinate<Scalar = X::Scalar>,
    {
        D2::from_si(self.second_si)
    }

    /// First-order directional change `f'(x) · dx`, typed as `Y`.
    #[inline]
    #[must_use]
    pub fn directional_first(&self, dx: X) -> Y {
        Y::from_si(self.first_si * dx.into_si())
    }

    /// Second-order curvature contribution `f''(x) · dx²`, typed as `Y`.
    #[inline]
    #[must_use]
    pub fn directional_second(&self, dx: X) -> Y {
        let h = dx.into_si();

        Y::from_si(self.second_si * h * h)
    }

    /// Second-order Taylor approximation `f(x) + f'(x) dx + ½ f''(x) dx²`, typed as `Y`.
    #[inline]
    #[must_use]
    pub fn taylor_second_order(&self, dx: X) -> Y {
        let h = dx.into_si();
        let half = X::Scalar::from_f64(0.5);
        let delta = h * (self.first_si + half * self.second_si * h);

        Y::from_si(self.value.into_si() + delta)
    }
}

/// Evaluate a scalar SI model together with its exact first and second derivatives
/// at a typed input `at`, returning a typed [`SecondDerivative<X, Y>`].
///
/// The closure receives `at.into_si()` seeded as [`HyperDual::variable`] and
/// returns the model output in canonical SI units of `Y`.
///
/// # Errors
///
/// Returns [`Error::NonFinite`] if `at`, the primal output, or either derivative
/// is non-finite.
pub fn second_derivative<X, Y>(
    model: impl Fn(HyperDual<X::Scalar>) -> HyperDual<X::Scalar>,
    at: X,
) -> Result<SecondDerivative<X, Y>, Error>
where
    X: Coordinate,
    Y: Coordinate<Scalar = X::Scalar>,
{
    try_second_derivative(|x| Ok::<_, core::convert::Infallible>(model(x)), at)
        .map_err(LinearizationError::into_differentiation)
}

/// Fallible version of [`second_derivative`], preserving the model's error type.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] with [`Error::NonFinite`] if `at`,
/// the primal output, or either derivative is non-finite.
pub fn try_second_derivative<X, Y, E>(
    model: impl Fn(HyperDual<X::Scalar>) -> Result<HyperDual<X::Scalar>, E>,
    at: X,
) -> Result<SecondDerivative<X, Y>, LinearizationError<E>>
where
    X: Coordinate,
    Y: Coordinate<Scalar = X::Scalar>,
{
    let x_si = at.into_si();

    if !x_si.is_finite() {
        return Err(Error::NonFinite.into());
    }

    let out = model(HyperDual::variable(x_si)).map_err(LinearizationError::Model)?;

    if !out.is_finite() {
        return Err(Error::NonFinite.into());
    }

    Ok(SecondDerivative {
        value: Y::from_si(out.value),
        first_si: out.eps1,
        second_si: out.eps12,
        _input: PhantomData,
    })
}

/// Primal value, canonical-SI gradient, and symmetric canonical-SI Hessian for a
/// scalar physical model over a typed [`QuantitySpace`].
#[must_use]
pub struct TypedHessian<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> {
    /// Model output `f(state)` evaluated at the expansion point.
    pub value: Y,
    /// Gradient vector `∇f(state)` in canonical SI coordinates.
    pub gradient_si: S::Array<S::Scalar>,
    /// Symmetric `N × N` Hessian matrix `H[i][j] = ∂²f / (∂x_i ∂x_j)` in canonical SI coordinates.
    pub hessian_si: S::Array<S::Array<S::Scalar>>,
    /// Number of model evaluations performed (`N * (N + 1) / 2` for forward
    /// [`HyperDual`] Hessians, or `N` for Forward-over-Reverse Hessians).
    pub evaluations: usize,
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> Clone for TypedHessian<S, Y> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> Copy for TypedHessian<S, Y> {}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar> + PartialEq> PartialEq
    for TypedHessian<S, Y>
{
    fn eq(&self, other: &Self) -> bool {
        if self.value != other.value
            || self.evaluations != other.evaluations
            || self.gradient_si.as_ref() != other.gradient_si.as_ref()
        {
            return false;
        }

        self.hessian_si
            .as_ref()
            .iter()
            .zip(other.hessian_si.as_ref())
            .all(|(a, b)| a.as_ref() == b.as_ref())
    }
}

struct HessianMatrixDebug<'a, S: QuantitySpace>(&'a S::Array<S::Array<S::Scalar>>);

impl<S: QuantitySpace> fmt::Debug for HessianMatrixDebug<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut list = f.debug_list();

        for row in self.0.as_ref() {
            list.entry(&row.as_ref());
        }

        list.finish()
    }
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar> + fmt::Debug> fmt::Debug
    for TypedHessian<S, Y>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TypedHessian")
            .field("value", &self.value)
            .field("gradient_si", &self.gradient_si.as_ref())
            .field("hessian_si", &HessianMatrixDebug::<S>(&self.hessian_si))
            .field("evaluations", &self.evaluations)
            .finish()
    }
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> TypedHessian<S, Y> {
    /// Canonical-SI Hessian entry `(row, col)`.
    #[inline]
    #[must_use]
    pub fn entry_si(&self, row: usize, col: usize) -> S::Scalar {
        self.hessian_si.as_ref()[row].as_ref()[col]
    }

    /// First-order directional derivative `∇f(state) · dx`, typed as `Y`.
    #[must_use]
    pub fn directional_derivative(&self, dx: S) -> Y {
        let dx_coords = dx.into_coordinates();
        let mut sum = S::Scalar::zero();

        for (&g, &d) in self.gradient_si.as_ref().iter().zip(dx_coords.as_ref()) {
            sum += g * d;
        }

        Y::from_si(sum)
    }

    /// Bilinear Hessian quadratic form `uᵀ H v`, typed as `Y`.
    #[must_use]
    pub fn quadratic_form(&self, u: S, v: S) -> Y {
        let u_coords = u.into_coordinates();
        let v_coords = v.into_coordinates();
        let mut total = S::Scalar::zero();

        for (&ui, row) in u_coords.as_ref().iter().zip(self.hessian_si.as_ref()) {
            let mut row_dot = S::Scalar::zero();

            for (&hij, &vj) in row.as_ref().iter().zip(v_coords.as_ref()) {
                row_dot += hij * vj;
            }

            total += ui * row_dot;
        }

        Y::from_si(total)
    }

    /// Second-order Taylor approximation `f(state) + ∇f(state) · dx + ½ dxᵀ H dx`, typed as `Y`.
    #[must_use]
    pub fn taylor_second_order(&self, dx: S) -> Y {
        let dx_coords = dx.into_coordinates();
        let mut first = S::Scalar::zero();
        let mut second = S::Scalar::zero();

        for ((&di, &gi), row) in dx_coords
            .as_ref()
            .iter()
            .zip(self.gradient_si.as_ref())
            .zip(self.hessian_si.as_ref())
        {
            first += gi * di;

            let mut row_dot = S::Scalar::zero();

            for (&hij, &dj) in row.as_ref().iter().zip(dx_coords.as_ref()) {
                row_dot += hij * dj;
            }

            second += di * row_dot;
        }

        let half = S::Scalar::from_f64(0.5);

        Y::from_si(self.value.into_si() + first + half * second)
    }
}

/// Compute the value, gradient, and exact symmetric Hessian of a scalar physical model
/// over a [`QuantitySpace`] `S`, evaluating the upper triangle (`N * (N + 1) / 2` calls).
///
/// The closure receives `state`'s canonical SI coordinates seeded with [`HyperDual`]
/// components and returns the output in canonical SI units of `Y`.
///
/// # Errors
///
/// Returns [`Error::EmptySpace`] if `S::DIMENSION == 0`, [`Error::NonFinite`] if
/// any input coordinate, primal output, gradient entry, or Hessian entry is non-finite,
/// or [`Error::InconsistentModel`] if the primal output differs across passes.
pub fn hessian<S, Y>(
    model: impl Fn(S::Array<HyperDual<S::Scalar>>) -> HyperDual<S::Scalar>,
    state: S,
) -> Result<TypedHessian<S, Y>, Error>
where
    S: QuantitySpace,
    Y: Coordinate<Scalar = S::Scalar>,
{
    try_hessian(|x| Ok::<_, core::convert::Infallible>(model(x)), state)
        .map_err(LinearizationError::into_differentiation)
}

/// Fallible version of [`hessian`], preserving the model's error type.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `S::DIMENSION == 0`, any input,
/// output, gradient, or Hessian entry is non-finite, or primal outputs disagree
/// across passes.
pub fn try_hessian<S, Y, E>(
    model: impl Fn(S::Array<HyperDual<S::Scalar>>) -> Result<HyperDual<S::Scalar>, E>,
    state: S,
) -> Result<TypedHessian<S, Y>, LinearizationError<E>>
where
    S: QuantitySpace,
    Y: Coordinate<Scalar = S::Scalar>,
{
    let dim = S::DIMENSION;

    if dim == 0 {
        return Err(Error::EmptySpace.into());
    }

    let coords = state.into_coordinates();

    if !coords.as_ref().iter().all(|x| x.is_finite()) {
        return Err(Error::NonFinite.into());
    }

    let mut seeds = S::splat(HyperDual::ZERO);

    for (dst, &x) in seeds.as_mut().iter_mut().zip(coords.as_ref()) {
        *dst = HyperDual::constant(x);
    }

    let mut primal: Option<S::Scalar> = None;
    let mut gradient_si = S::splat(S::Scalar::zero());
    let mut hessian_si = S::splat(S::splat(S::Scalar::zero()));
    let mut evaluations = 0usize;

    for i in 0..dim {
        seeds.as_mut()[i] = HyperDual::variable(coords.as_ref()[i]);

        let diag = model(seeds).map_err(LinearizationError::Model)?;
        evaluations += 1;

        if !diag.is_finite() {
            return Err(Error::NonFinite.into());
        }

        if let Some(prev) = primal {
            if diag.value != prev {
                return Err(Error::InconsistentModel.into());
            }
        } else {
            primal = Some(diag.value);
        }

        gradient_si.as_mut()[i] = diag.eps1;
        hessian_si.as_mut()[i].as_mut()[i] = diag.eps12;

        seeds.as_mut()[i] = HyperDual::partial1(coords.as_ref()[i]);

        for j in (i + 1)..dim {
            seeds.as_mut()[j] = HyperDual::partial2(coords.as_ref()[j]);

            let mixed = model(seeds).map_err(LinearizationError::Model)?;
            seeds.as_mut()[j] = HyperDual::constant(coords.as_ref()[j]);
            evaluations += 1;

            if !mixed.is_finite() {
                return Err(Error::NonFinite.into());
            }

            if let Some(prev) = primal
                && mixed.value != prev
            {
                return Err(Error::InconsistentModel.into());
            }

            hessian_si.as_mut()[i].as_mut()[j] = mixed.eps12;
            hessian_si.as_mut()[j].as_mut()[i] = mixed.eps12;
        }

        seeds.as_mut()[i] = HyperDual::constant(coords.as_ref()[i]);
    }

    Ok(TypedHessian {
        value: Y::from_si(primal.ok_or(Error::EmptySpace)?),
        gradient_si,
        hessian_si,
        evaluations,
    })
}

/// Primal value, gradient vector, and row-major symmetric Hessian for a
/// runtime-sized scalar model over `&[F]`.
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct DynamicHessian<F> {
    /// Model output evaluated at the expansion point.
    pub value: F,
    /// Gradient vector `∇f(x)` of length `dim`.
    pub gradient: Vec<F>,
    /// Row-major `dim × dim` symmetric Hessian matrix `H[i * dim + j] = ∂²f / (∂x_i ∂x_j)`.
    pub hessian: Vec<F>,
    /// Number of model evaluations performed (`dim * (dim + 1) / 2` for forward
    /// [`HyperDual`] Hessians, or `dim` for Forward-over-Reverse Hessians).
    pub evaluations: usize,
    dim: usize,
}

impl<F: RealScalar> DynamicHessian<F> {
    /// Input space dimension.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Borrow row `row` of the symmetric Hessian (`length == self.dim()`).
    #[inline]
    #[must_use]
    pub fn row(&self, row: usize) -> &[F] {
        let start = row * self.dim;

        &self.hessian[start..start + self.dim]
    }

    /// Hessian entry `(row, col)`.
    #[inline]
    #[must_use]
    pub fn entry(&self, row: usize, col: usize) -> F {
        self.hessian[row * self.dim + col]
    }

    /// First-order directional derivative `∇f(x) · dx`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidStep`] if `dx.len() != self.dim()`.
    pub fn directional_derivative(&self, dx: &[F]) -> Result<F, Error> {
        if dx.len() != self.dim {
            return Err(Error::InvalidStep);
        }

        let mut sum = F::zero();

        for (&g, &d) in self.gradient.iter().zip(dx) {
            sum += g * d;
        }

        Ok(sum)
    }

    /// Bilinear Hessian quadratic form `uᵀ H v`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidStep`] if `u.len() != self.dim()` or `v.len() != self.dim()`.
    pub fn quadratic_form(&self, u: &[F], v: &[F]) -> Result<F, Error> {
        if u.len() != self.dim || v.len() != self.dim {
            return Err(Error::InvalidStep);
        }

        let mut total = F::zero();

        for (row, &ui) in u.iter().enumerate() {
            let mut row_dot = F::zero();

            for (&hij, &vj) in self.row(row).iter().zip(v) {
                row_dot += hij * vj;
            }

            total += ui * row_dot;
        }

        Ok(total)
    }

    /// Second-order Taylor approximation `f(x) + ∇f(x) · dx + ½ dxᵀ H dx`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidStep`] if `dx.len() != self.dim()`.
    pub fn taylor_second_order(&self, dx: &[F]) -> Result<F, Error> {
        if dx.len() != self.dim {
            return Err(Error::InvalidStep);
        }

        let mut first = F::zero();
        let mut second = F::zero();

        for (row, (&di, &gi)) in dx.iter().zip(&self.gradient).enumerate() {
            first += gi * di;

            let mut row_dot = F::zero();

            for (&hij, &dj) in self.row(row).iter().zip(dx) {
                row_dot += hij * dj;
            }

            second += di * row_dot;
        }

        Ok(self.value + first + F::from_f64(0.5) * second)
    }
}

/// Compute the value, gradient, and exact symmetric Hessian of a runtime-sized
/// scalar model `f(&[HyperDual<F>]) -> HyperDual<F>` in `n * (n + 1) / 2` passes.
///
/// # Errors
///
/// Returns [`Error::EmptySpace`] if `state` is empty, [`Error::NonFinite`] if
/// any input, primal output, gradient entry, or Hessian entry is non-finite, or
/// [`Error::InconsistentModel`] if the primal value changes across passes.
pub fn hessian_dynamic<F: RealScalar>(
    model: impl Fn(&[HyperDual<F>]) -> HyperDual<F>,
    state: &[F],
) -> Result<DynamicHessian<F>, Error> {
    try_hessian_dynamic(|x| Ok::<_, core::convert::Infallible>(model(x)), state)
        .map_err(LinearizationError::into_differentiation)
}

/// Fallible runtime-sized Hessian computation over `&[F]`.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `state` is empty, any input,
/// primal output, gradient entry, or Hessian entry is non-finite, or primal
/// outputs disagree across passes.
pub fn try_hessian_dynamic<F: RealScalar, E>(
    model: impl Fn(&[HyperDual<F>]) -> Result<HyperDual<F>, E>,
    state: &[F],
) -> Result<DynamicHessian<F>, LinearizationError<E>> {
    let dim = state.len();

    if dim == 0 {
        return Err(Error::EmptySpace.into());
    }

    if !state.iter().all(|x| x.is_finite()) {
        return Err(Error::NonFinite.into());
    }

    let mut seeds: Vec<HyperDual<F>> = state.iter().copied().map(HyperDual::constant).collect();
    let mut gradient = vec![F::zero(); dim];
    let mut hessian = vec![F::zero(); dim * dim];
    let mut primal: Option<F> = None;
    let mut evaluations = 0usize;

    for i in 0..dim {
        seeds[i] = HyperDual::variable(state[i]);

        let diag = model(&seeds).map_err(LinearizationError::Model)?;
        evaluations += 1;

        if !diag.is_finite() {
            return Err(Error::NonFinite.into());
        }

        if let Some(prev) = primal {
            if diag.value != prev {
                return Err(Error::InconsistentModel.into());
            }
        } else {
            primal = Some(diag.value);
        }

        gradient[i] = diag.eps1;
        hessian[i * dim + i] = diag.eps12;

        seeds[i] = HyperDual::partial1(state[i]);

        for j in (i + 1)..dim {
            seeds[j] = HyperDual::partial2(state[j]);

            let mixed = model(&seeds).map_err(LinearizationError::Model)?;
            seeds[j] = HyperDual::constant(state[j]);
            evaluations += 1;

            if !mixed.is_finite() {
                return Err(Error::NonFinite.into());
            }

            if let Some(prev) = primal
                && mixed.value != prev
            {
                return Err(Error::InconsistentModel.into());
            }

            hessian[i * dim + j] = mixed.eps12;
            hessian[j * dim + i] = mixed.eps12;
        }

        seeds[i] = HyperDual::constant(state[i]);
    }

    Ok(DynamicHessian {
        value: primal.ok_or(Error::EmptySpace)?,
        gradient,
        hessian,
        evaluations,
        dim,
    })
}

// ── Forward-over-Reverse O(N) Hessians & Hessian-Vector Products ─────────────

#[inline]
fn dual_recip<F: Float>(u: ScalarDual<F>) -> ScalarDual<F> {
    let inv = F::ONE / u.value;

    if inv.is_normal() {
        return ScalarDual::new(inv, -(u.tangent * inv) * inv);
    }

    u.recip()
}

#[inline]
fn dual_div<F: Float>(a: ScalarDual<F>, b: ScalarDual<F>) -> ScalarDual<F> {
    let inv = F::ONE / b.value;

    if inv.is_normal() {
        let value = a.value * inv;
        let tangent = (-value).mul_add(b.tangent * inv, a.tangent * inv);

        return ScalarDual::new(value, tangent);
    }

    a / b
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct DualTapeNode<F> {
    parents: [usize; 2],
    partials: [ScalarDual<F>; 2],
    arity: u8,
}

impl<F: Float> DualTapeNode<F> {
    #[inline]
    const fn empty() -> Self {
        Self {
            parents: [0, 0],
            partials: [ScalarDual::ZERO, ScalarDual::ZERO],
            arity: 0,
        }
    }
}

/// Reusable dual-valued Wengert tape for Forward-over-Reverse second-order AD.
///
/// Recording a scalar model $f: \mathbb{R}^N \to \mathbb{R}$ with inputs seeded
/// as `x_i + v_i ε` and running [`Self::backward_into`] yields both the exact
/// gradient `∇f(x)` (primal adjoints) and exact Hessian-vector product `H(x) v`
/// (tangent adjoints) in a single reverse sweep, enabling exact `N × N` Hessians
/// in `N` passes rather than `N * (N + 1) / 2`.
pub struct DualReverseTape<F> {
    nodes: RefCell<Vec<DualTapeNode<F>>>,
}

impl<F: Float> Default for DualReverseTape<F> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<F: Float> fmt::Debug for DualReverseTape<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DualReverseTape")
            .field("len", &self.len())
            .field("capacity", &self.capacity())
            .finish()
    }
}

impl<F: Float> DualReverseTape<F> {
    /// Construct an empty dual Wengert tape.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: RefCell::new(Vec::new()),
        }
    }

    /// Construct a tape pre-allocated for `capacity` operation nodes so repeated
    /// passes after [`Self::reset`] perform zero tape reallocations.
    #[inline]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            nodes: RefCell::new(Vec::with_capacity(capacity)),
        }
    }

    /// Number of recorded nodes currently on the tape.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.borrow().len()
    }

    /// Whether no nodes are currently recorded on the tape.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.borrow().is_empty()
    }

    /// Allocated node capacity of the tape.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.nodes.borrow().capacity()
    }

    /// Clear all recorded nodes while retaining allocated capacity for reuse.
    #[inline]
    pub fn reset(&self) {
        self.nodes.borrow_mut().clear();
    }

    /// Push a leaf variable seeded with primal `value` and forward tangent `tangent`.
    #[inline]
    pub fn var(&self, value: F, tangent: F) -> DualRevVar<'_, F> {
        self.var_dual(ScalarDual::new(value, tangent))
    }

    /// Push a leaf variable carrying an explicit [`ScalarDual`] seed.
    #[inline]
    pub fn var_dual(&self, dual: ScalarDual<F>) -> DualRevVar<'_, F> {
        let mut nodes = self.nodes.borrow_mut();
        let id = nodes.len();
        nodes.push(DualTapeNode::empty());

        DualRevVar {
            id,
            dual,
            tape: self,
        }
    }

    /// Push a constant leaf with zero forward tangent.
    #[inline]
    pub fn constant(&self, value: F) -> DualRevVar<'_, F> {
        self.var_dual(ScalarDual::constant(value))
    }

    #[inline]
    fn push_unary(
        &self,
        parent: usize,
        partial: ScalarDual<F>,
        dual: ScalarDual<F>,
    ) -> DualRevVar<'_, F> {
        let mut nodes = self.nodes.borrow_mut();
        let id = nodes.len();
        nodes.push(DualTapeNode {
            parents: [parent, 0],
            partials: [partial, ScalarDual::ZERO],
            arity: 1,
        });

        DualRevVar {
            id,
            dual,
            tape: self,
        }
    }

    #[inline]
    fn push_binary(
        &self,
        p0: usize,
        d0: ScalarDual<F>,
        p1: usize,
        d1: ScalarDual<F>,
        dual: ScalarDual<F>,
    ) -> DualRevVar<'_, F> {
        let mut nodes = self.nodes.borrow_mut();
        let id = nodes.len();
        nodes.push(DualTapeNode {
            parents: [p0, p1],
            partials: [d0, d1],
            arity: 2,
        });

        DualRevVar {
            id,
            dual,
            tape: self,
        }
    }

    /// Run a dual-valued reverse adjoint sweep seeded with `adjoints[output.id()] = 1 + 0ε`.
    ///
    /// Upon success, for every leaf input `i`, `adjoints[i].value` holds the exact
    /// gradient component `∂f / ∂x_i` and `adjoints[i].tangent` holds the exact
    /// Hessian-vector product entry `(H(x) v)_i`.
    ///
    /// # Errors
    ///
    /// Returns [`ReverseError::InvalidVariable`] if `output` does not belong to the
    /// active tape length, or [`ReverseError::LengthMismatch`] if
    /// `adjoints.len() < self.len()`.
    pub fn backward_into(
        &self,
        output: DualRevVar<'_, F>,
        adjoints: &mut [ScalarDual<F>],
    ) -> Result<(), ReverseError> {
        let nodes = self.nodes.borrow();
        let len = nodes.len();

        if output.id >= len {
            return Err(ReverseError::InvalidVariable { id: output.id, len });
        }

        if adjoints.len() < len {
            return Err(ReverseError::LengthMismatch {
                expected: len,
                actual: adjoints.len(),
            });
        }

        for slot in &mut adjoints[..len] {
            *slot = ScalarDual::ZERO;
        }

        adjoints[output.id] = ScalarDual::ONE;

        for i in (0..=output.id).rev() {
            let adj = adjoints[i];

            if adj.value == F::ZERO && adj.tangent == F::ZERO {
                continue;
            }

            let node = nodes[i];

            if node.arity >= 1 {
                let p = node.partials[0];
                let dst = &mut adjoints[node.parents[0]];
                dst.value = adj.value.mul_add(p.value, dst.value);
                dst.tangent = adj
                    .tangent
                    .mul_add(p.value, adj.value.mul_add(p.tangent, dst.tangent));
            }

            if node.arity == 2 {
                let p = node.partials[1];
                let dst = &mut adjoints[node.parents[1]];
                dst.value = adj.value.mul_add(p.value, dst.value);
                dst.tangent = adj
                    .tangent
                    .mul_add(p.value, adj.value.mul_add(p.tangent, dst.tangent));
            }
        }

        Ok(())
    }
}

/// Active Forward-over-Reverse variable recorded on a [`DualReverseTape`].
///
/// Lightweight (`Copy`), supporting standard arithmetic operators and smooth
/// elementary functions for `O(N)` Hessians and single-pass Hessian-vector products.
#[must_use]
pub struct DualRevVar<'t, F> {
    id: usize,
    dual: ScalarDual<F>,
    tape: &'t DualReverseTape<F>,
}

impl<F: Copy> Copy for DualRevVar<'_, F> {}

impl<F: Copy> Clone for DualRevVar<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: fmt::Debug> fmt::Debug for DualRevVar<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DualRevVar")
            .field("id", &self.id)
            .field("dual", &self.dual)
            .finish()
    }
}

impl<'t, F: Float> DualRevVar<'t, F> {
    /// Node index on the owning [`DualReverseTape`].
    #[inline]
    #[must_use]
    pub const fn id(self) -> usize {
        self.id
    }

    /// Underlying first-order [`ScalarDual`] value (`value + tangent ε`).
    #[inline]
    pub const fn dual(self) -> ScalarDual<F> {
        self.dual
    }

    /// Primal scalar value `f(x)`.
    #[inline]
    #[must_use]
    pub const fn value(self) -> F {
        self.dual.value
    }

    /// Forward directional tangent `df(x) · v`.
    #[inline]
    #[must_use]
    pub const fn tangent(self) -> F {
        self.dual.tangent
    }

    /// Borrow the owning [`DualReverseTape`] (for example, to push constants).
    #[inline]
    #[must_use]
    pub const fn tape(self) -> &'t DualReverseTape<F> {
        self.tape
    }

    /// Return `true` if both primal value and forward tangent are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.dual.value.is_finite() && self.dual.tangent.is_finite()
    }

    /// Square `self * self`.
    #[inline]
    pub fn square(self) -> Self {
        let two = F::from_f64(2.0);
        let val = self.dual * self.dual;
        let d0 = ScalarDual::new(two * self.dual.value, two * self.dual.tangent);

        self.tape.push_unary(self.id, d0, val)
    }

    /// Multiplicative reciprocal `1 / self`.
    #[inline]
    pub fn recip(self) -> Self {
        let inv = dual_recip(self.dual);

        self.tape.push_unary(self.id, -(inv * inv), inv)
    }

    /// Absolute value `|self|` (subgradient `signum(self)` away from zero, `0` at zero).
    #[inline]
    pub fn abs(self) -> Self {
        if self.dual.value > F::ZERO {
            self.tape.push_unary(self.id, ScalarDual::ONE, self.dual)
        } else if self.dual.value < F::ZERO {
            self.tape
                .push_unary(self.id, -ScalarDual::<F>::ONE, -self.dual)
        } else {
            self.tape
                .push_unary(self.id, ScalarDual::ZERO, ScalarDual::ZERO)
        }
    }

    /// Fused multiply-add `self * a + b`.
    #[inline]
    pub fn mul_add(self, a: Self, b: Self) -> Self {
        (self * a) + b
    }

    /// Principal square root `sqrt(self)`.
    #[inline]
    pub fn sqrt(self) -> Self {
        let s = self.dual.sqrt();
        let d0 = dual_recip(s + s);

        self.tape.push_unary(self.id, d0, s)
    }

    /// Real cube root `cbrt(self)`.
    #[inline]
    pub fn cbrt(self) -> Self {
        let c = self.dual.cbrt();
        let d0 = dual_recip((c * c) * F::from_f64(3.0));

        self.tape.push_unary(self.id, d0, c)
    }

    /// Integer power `self^n`.
    #[inline]
    pub fn powi(self, n: i32) -> Self {
        match n {
            0 => return self.tape.constant(F::ONE),
            1 => return self,
            2 => return self.square(),
            -1 => return self.recip(),
            _ => {}
        }

        let ef = F::from_f64(f64::from(n));

        if n > 2 {
            let p_m1 = self.dual.powi(n - 1);
            let val = p_m1 * self.dual;
            let d0 = p_m1 * ef;

            return self.tape.push_unary(self.id, d0, val);
        }

        let val = self.dual.powi(n);
        let d0 = if val.value.is_normal() && (F::ONE / self.dual.value).is_normal() {
            dual_div(val, self.dual) * ef
        } else {
            match n.checked_sub(1) {
                Some(prev) => self.dual.powi(prev) * ef,
                None => dual_div(val, self.dual) * ef,
            }
        };

        self.tape.push_unary(self.id, d0, val)
    }

    /// Real power `self^p` for a constant real exponent `p`.
    #[inline]
    pub fn powf(self, p: F) -> Self {
        if p == F::ZERO {
            return self.tape.constant(Elementary::powf(self.dual.value, p));
        }

        if p == F::ONE {
            return self;
        }

        if p == -F::ONE {
            return self.recip();
        }

        if p == F::from_f64(2.0) {
            return self.square();
        }

        let val = self.dual.powf_real(p);
        let d0 = if val.value.is_normal() && (F::ONE / self.dual.value).is_normal() {
            dual_div(val, self.dual) * p
        } else {
            self.dual.powf_real(p - F::ONE) * p
        };

        self.tape.push_unary(self.id, d0, val)
    }

    /// General power `self^exp` where both base and exponent are active variables.
    #[inline]
    pub fn pow_var(self, exp: Self) -> Self {
        let val = self.dual.powf(exp.dual);
        let ln_u = self.dual.ln();
        let d_base = if val.value.is_normal() && (F::ONE / self.dual.value).is_normal() {
            exp.dual * dual_div(val, self.dual)
        } else {
            exp.dual * self.dual.powf(exp.dual - F::ONE)
        };
        let d_exp = val * ln_u;

        self.tape.push_binary(self.id, d_base, exp.id, d_exp, val)
    }

    /// Natural exponential `exp(self)`.
    #[inline]
    pub fn exp(self) -> Self {
        let e = self.dual.exp();

        self.tape.push_unary(self.id, e, e)
    }

    /// Base-two exponential `2^self`.
    #[inline]
    pub fn exp2(self) -> Self {
        let e = self.dual.exp2();

        self.tape.push_unary(self.id, e * F::LN_2, e)
    }

    /// `exp(self) - 1`, preserving accuracy near zero.
    #[inline]
    pub fn exp_m1(self) -> Self {
        self.tape
            .push_unary(self.id, self.dual.exp(), self.dual.exp_m1())
    }

    /// Natural logarithm `ln(self)`.
    #[inline]
    pub fn ln(self) -> Self {
        self.tape
            .push_unary(self.id, dual_recip(self.dual), self.dual.ln())
    }

    /// `ln(1 + self)`, preserving accuracy near zero.
    #[inline]
    pub fn ln_1p(self) -> Self {
        self.tape
            .push_unary(self.id, dual_recip(self.dual + F::ONE), self.dual.ln_1p())
    }

    /// Logarithm in an arbitrary positive real `base`.
    #[inline]
    pub fn log(self, base: F) -> Self {
        let d0 = dual_recip(self.dual) / base.ln();

        self.tape.push_unary(self.id, d0, self.dual.log(base))
    }

    /// Base-two logarithm `log2(self)`.
    #[inline]
    pub fn log2(self) -> Self {
        self.tape
            .push_unary(self.id, dual_recip(self.dual) * F::LOG2_E, self.dual.log2())
    }

    /// Base-ten logarithm `log10(self)`.
    #[inline]
    pub fn log10(self) -> Self {
        self.tape.push_unary(
            self.id,
            dual_recip(self.dual) * F::LOG10_E,
            self.dual.log10(),
        )
    }

    /// Simultaneous `(sin(self), cos(self))` in radians.
    #[inline]
    pub fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.dual.sin_cos();

        (
            self.tape.push_unary(self.id, c, s),
            self.tape.push_unary(self.id, -s, c),
        )
    }

    /// Sine `sin(self)` in radians.
    #[inline]
    pub fn sin(self) -> Self {
        let (s, c) = self.dual.sin_cos();

        self.tape.push_unary(self.id, c, s)
    }

    /// Cosine `cos(self)` in radians.
    #[inline]
    pub fn cos(self) -> Self {
        let (s, c) = self.dual.sin_cos();

        self.tape.push_unary(self.id, -s, c)
    }

    /// Tangent `tan(self)` in radians.
    #[inline]
    pub fn tan(self) -> Self {
        let (s, c) = self.dual.sin_cos();
        let inv_c = dual_recip(c);
        let t = s * inv_c;
        let sec2 = inv_c * inv_c;

        self.tape.push_unary(self.id, sec2, t)
    }

    /// Principal inverse sine `asin(self)` in radians.
    #[inline]
    pub fn asin(self) -> Self {
        let one = ScalarDual::<F>::ONE;
        let denom = ((one - self.dual) * (one + self.dual)).sqrt();

        self.tape
            .push_unary(self.id, dual_recip(denom), self.dual.asin())
    }

    /// Principal inverse cosine `acos(self)` in radians.
    #[inline]
    pub fn acos(self) -> Self {
        let one = ScalarDual::<F>::ONE;
        let denom = ((one - self.dual) * (one + self.dual)).sqrt();

        self.tape
            .push_unary(self.id, -dual_recip(denom), self.dual.acos())
    }

    /// Principal inverse tangent `atan(self)` in radians.
    #[inline]
    pub fn atan(self) -> Self {
        let denom = self.dual * self.dual + F::ONE;
        let d0 = if (F::ONE / denom.value).is_normal() {
            dual_recip(denom)
        } else {
            let h = F::ONE.hypot(self.dual.value);
            let inv_h = F::ONE / h;
            let u_s = self.dual * inv_h;
            let scaled = u_s * u_s + inv_h * inv_h;

            (dual_recip(scaled) * inv_h) * inv_h
        };

        self.tape.push_unary(self.id, d0, self.dual.atan())
    }

    /// Four-quadrant inverse tangent `atan2(self, x)` in radians.
    #[inline]
    pub fn atan2(self, x: Self) -> Self {
        let val = self.dual.atan2(x.dual);
        let r0 = x.dual.value.hypot(self.dual.value);
        let inv_r0 = F::ONE / r0;

        let (d_y, d_x) = if inv_r0.is_normal() {
            let xs = x.dual * inv_r0;
            let ys = self.dual * inv_r0;
            let inv_r2 = dual_recip(xs * xs + ys * ys) * inv_r0;

            (xs * inv_r2, -ys * inv_r2)
        } else {
            let xs = x.dual / r0;
            let ys = self.dual / r0;
            let inv_r2 = dual_recip(xs * xs + ys * ys) / r0;

            (xs * inv_r2, -ys * inv_r2)
        };

        self.tape.push_binary(self.id, d_y, x.id, d_x, val)
    }

    /// Simultaneous `(sinh(self), cosh(self))`.
    #[inline]
    pub fn sinh_cosh(self) -> (Self, Self) {
        let (s, c) = self.dual.sinh_cosh();

        (
            self.tape.push_unary(self.id, c, s),
            self.tape.push_unary(self.id, s, c),
        )
    }

    /// Hyperbolic sine `sinh(self)`.
    #[inline]
    pub fn sinh(self) -> Self {
        let (s, c) = self.dual.sinh_cosh();

        self.tape.push_unary(self.id, c, s)
    }

    /// Hyperbolic cosine `cosh(self)`.
    #[inline]
    pub fn cosh(self) -> Self {
        let (s, c) = self.dual.sinh_cosh();

        self.tape.push_unary(self.id, s, c)
    }

    /// Hyperbolic tangent `tanh(self)`.
    #[inline]
    pub fn tanh(self) -> Self {
        let (s, c) = self.dual.sinh_cosh();
        let inv_c0 = F::ONE / c.value;

        if inv_c0.is_normal() {
            let inv_c = dual_recip(c);
            let t = s * inv_c;
            let sech2 = inv_c * inv_c;

            return self.tape.push_unary(self.id, sech2, t);
        }

        let t = self.dual.tanh();
        let sech2 = ScalarDual::<F>::ONE - t * t;

        self.tape.push_unary(self.id, sech2, t)
    }

    /// Inverse hyperbolic sine `asinh(self)`.
    #[inline]
    pub fn asinh(self) -> Self {
        let denom = self.dual * self.dual + F::ONE;
        let d0 = if (F::ONE / denom.value).is_normal() {
            dual_recip(denom.sqrt())
        } else {
            let h = F::ONE.hypot(self.dual.value);
            let inv_h = F::ONE / h;
            let u_s = self.dual * inv_h;
            let scaled = (u_s * u_s + inv_h * inv_h).sqrt();

            dual_recip(scaled) * inv_h
        };

        self.tape.push_unary(self.id, d0, self.dual.asinh())
    }

    /// Inverse hyperbolic cosine `acosh(self)`.
    #[inline]
    pub fn acosh(self) -> Self {
        let denom = (self.dual - F::ONE).sqrt() * (self.dual + F::ONE).sqrt();

        self.tape
            .push_unary(self.id, dual_recip(denom), self.dual.acosh())
    }

    /// Inverse hyperbolic tangent `atanh(self)`.
    #[inline]
    pub fn atanh(self) -> Self {
        let one = ScalarDual::<F>::ONE;
        let denom = (one - self.dual) * (one + self.dual);

        self.tape
            .push_unary(self.id, dual_recip(denom), self.dual.atanh())
    }

    /// Euclidean norm `sqrt(self^2 + other^2)` without intermediate overflow.
    #[inline]
    pub fn hypot(self, other: Self) -> Self {
        let r0 = self.dual.value.hypot(other.dual.value);

        if r0 == F::ZERO {
            if self.dual.tangent == F::ZERO && other.dual.tangent == F::ZERO {
                return self.tape.push_binary(
                    self.id,
                    ScalarDual::ZERO,
                    other.id,
                    ScalarDual::ZERO,
                    ScalarDual::ZERO,
                );
            }

            let nan_d = ScalarDual::new(F::NAN, F::NAN);
            return self.tape.push_binary(
                self.id,
                nan_d,
                other.id,
                nan_d,
                ScalarDual::new(F::ZERO, F::NAN),
            );
        }

        let inv_r0 = F::ONE / r0;

        let (us, ws) = if inv_r0.is_normal() {
            (self.dual * inv_r0, other.dual * inv_r0)
        } else {
            (self.dual / r0, other.dual / r0)
        };

        let hs = (us * us + ws * ws).sqrt();
        let val = hs * r0;
        let inv_hs = dual_recip(hs);
        let d_u = us * inv_hs;
        let d_w = ws * inv_hs;

        self.tape.push_binary(self.id, d_u, other.id, d_w, val)
    }

    /// Error function `erf(self)`.
    #[inline]
    pub fn erf(self) -> Self {
        let d0 = (-(self.dual * self.dual)).exp() * F::FRAC_2_SQRT_PI;

        self.tape.push_unary(self.id, d0, self.dual.erf())
    }

    /// Complementary error function `erfc(self)`.
    #[inline]
    pub fn erfc(self) -> Self {
        let d0 = -((-(self.dual * self.dual)).exp() * F::FRAC_2_SQRT_PI);

        self.tape.push_unary(self.id, d0, self.dual.erfc())
    }
}

impl<'t, F: Float> Neg for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        self.tape
            .push_unary(self.id, -ScalarDual::<F>::ONE, -self.dual)
    }
}

impl<'t, F: Float> Add for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.tape.push_binary(
            self.id,
            ScalarDual::ONE,
            rhs.id,
            ScalarDual::ONE,
            self.dual + rhs.dual,
        )
    }
}

impl<'t, F: Float> Sub for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.tape.push_binary(
            self.id,
            ScalarDual::ONE,
            rhs.id,
            -ScalarDual::<F>::ONE,
            self.dual - rhs.dual,
        )
    }
}

impl<'t, F: Float> Mul for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn mul(self, rhs: Self) -> Self {
        self.tape
            .push_binary(self.id, rhs.dual, rhs.id, self.dual, self.dual * rhs.dual)
    }
}

impl<'t, F: Float> Div for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: Self) -> Self {
        let inv = dual_recip(rhs.dual);
        let q = self.dual * inv;

        self.tape.push_binary(self.id, inv, rhs.id, -q * inv, q)
    }
}

impl<'t, F: Float> AddAssign for DualRevVar<'t, F> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<'t, F: Float> SubAssign for DualRevVar<'t, F> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl<'t, F: Float> MulAssign for DualRevVar<'t, F> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<'t, F: Float> DivAssign for DualRevVar<'t, F> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<'t, F: Float> Add<F> for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: F) -> Self {
        self.tape
            .push_unary(self.id, ScalarDual::ONE, self.dual + rhs)
    }
}

impl<'t, F: Float> Sub<F> for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: F) -> Self {
        self.tape
            .push_unary(self.id, ScalarDual::ONE, self.dual - rhs)
    }
}

impl<'t, F: Float> Mul<F> for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: F) -> Self {
        self.tape
            .push_unary(self.id, ScalarDual::constant(rhs), self.dual * rhs)
    }
}

impl<'t, F: Float> Div<F> for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: F) -> Self {
        let inv = F::ONE / rhs;

        if inv.is_normal() {
            return self
                .tape
                .push_unary(self.id, ScalarDual::constant(inv), self.dual * inv);
        }

        self.tape
            .push_unary(self.id, ScalarDual::constant(inv), self.dual / rhs)
    }
}

impl<'t, F: Float> AddAssign<F> for DualRevVar<'t, F> {
    #[inline]
    fn add_assign(&mut self, rhs: F) {
        *self = *self + rhs;
    }
}

impl<'t, F: Float> SubAssign<F> for DualRevVar<'t, F> {
    #[inline]
    fn sub_assign(&mut self, rhs: F) {
        *self = *self - rhs;
    }
}

impl<'t, F: Float> MulAssign<F> for DualRevVar<'t, F> {
    #[inline]
    fn mul_assign(&mut self, rhs: F) {
        *self = *self * rhs;
    }
}

impl<'t, F: Float> DivAssign<F> for DualRevVar<'t, F> {
    #[inline]
    fn div_assign(&mut self, rhs: F) {
        *self = *self / rhs;
    }
}

macro_rules! impl_left_scalar_dual_rev {
    ($($scalar:ty),+ $(,)?) => {
        $(
            impl<'t> Add<DualRevVar<'t, $scalar>> for $scalar {
                type Output = DualRevVar<'t, $scalar>;

                #[inline]
                fn add(self, rhs: DualRevVar<'t, $scalar>) -> Self::Output {
                    rhs.tape
                        .push_unary(rhs.id, ScalarDual::ONE, self + rhs.dual)
                }
            }

            impl<'t> Sub<DualRevVar<'t, $scalar>> for $scalar {
                type Output = DualRevVar<'t, $scalar>;

                #[inline]
                fn sub(self, rhs: DualRevVar<'t, $scalar>) -> Self::Output {
                    rhs.tape
                        .push_unary(rhs.id, -ScalarDual::<$scalar>::ONE, self - rhs.dual)
                }
            }

            impl<'t> Mul<DualRevVar<'t, $scalar>> for $scalar {
                type Output = DualRevVar<'t, $scalar>;

                #[inline]
                fn mul(self, rhs: DualRevVar<'t, $scalar>) -> Self::Output {
                    rhs.tape
                        .push_unary(rhs.id, ScalarDual::constant(self), self * rhs.dual)
                }
            }

            impl<'t> Div<DualRevVar<'t, $scalar>> for $scalar {
                type Output = DualRevVar<'t, $scalar>;

                #[inline]
                #[allow(clippy::suspicious_arithmetic_impl)]
                fn div(self, rhs: DualRevVar<'t, $scalar>) -> Self::Output {
                    let inv = dual_recip(rhs.dual);
                    let q = inv * self;

                    rhs.tape.push_unary(rhs.id, -q * inv, q)
                }
            }
        )+
    };
}

impl_left_scalar_dual_rev!(f32, f64);

#[inline]
fn check_dual_rev<F: Float>(value: DualRevVar<'_, F>) -> Result<DualRevVar<'_, F>, Error> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::NonFinite)
    }
}

macro_rules! impl_checked_dual_rev {
    ($scalar:ty) => {
        impl CheckedBranch for DualRevVar<'_, $scalar> {
            fn try_abs(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if self.value() == 0.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_dual_rev(self.abs())
            }

            fn try_min(self, other: Self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                let _ = check_dual_rev(other)?;

                if self.value() == other.value() {
                    return Err(Error::Nondifferentiable);
                }

                Ok(if self.value() < other.value() {
                    self
                } else {
                    other
                })
            }

            fn try_max(self, other: Self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                let _ = check_dual_rev(other)?;

                if self.value() == other.value() {
                    return Err(Error::Nondifferentiable);
                }

                Ok(if self.value() > other.value() {
                    self
                } else {
                    other
                })
            }

            fn try_clamp(self, lower: Self, upper: Self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                let _ = check_dual_rev(lower)?;
                let _ = check_dual_rev(upper)?;

                if lower.value() > upper.value() {
                    return Err(Error::OutsideDomain);
                }

                if lower.value() == upper.value()
                    || self.value() == lower.value()
                    || self.value() == upper.value()
                {
                    return Err(Error::Nondifferentiable);
                }

                Ok(if self.value() < lower.value() {
                    lower
                } else if self.value() > upper.value() {
                    upper
                } else {
                    self
                })
            }
        }

        impl SquareRoot for DualRevVar<'_, $scalar> {
            type Output = Self;

            fn try_sqrt(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if self.value() < 0.0 {
                    return Err(Error::OutsideDomain);
                }

                if self.value() == 0.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_dual_rev(self.sqrt())
            }
        }

        impl RealFunctions for DualRevVar<'_, $scalar> {
            fn try_exp(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.exp())
            }

            fn try_exp2(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.exp2())
            }

            fn try_exp_m1(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.exp_m1())
            }

            fn try_ln(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if self.value() <= 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_dual_rev(self.ln())
            }

            fn try_ln_1p(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if self.value() <= -1.0 {
                    return Err(Error::OutsideDomain);
                }

                check_dual_rev(self.ln_1p())
            }

            fn try_log2(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if self.value() <= 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_dual_rev(self.log2())
            }

            fn try_log10(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if self.value() <= 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_dual_rev(self.log10())
            }

            fn try_cbrt(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if self.value() == 0.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_dual_rev(self.cbrt())
            }

            fn try_powi(self, exponent: i32) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if exponent < 0 && self.value() == 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_dual_rev(self.powi(exponent))
            }

            fn try_powf(self, exponent: Self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                let _ = check_dual_rev(exponent)?;

                if self.value() < 0.0 || (self.value() == 0.0 && exponent.value() < 0.0) {
                    return Err(Error::OutsideDomain);
                }

                if self.value() == 0.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_dual_rev(self.pow_var(exponent))
            }

            fn try_sin(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.sin())
            }

            fn try_cos(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.cos())
            }

            fn try_tan(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if Elementary::cos(self.value()) == 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_dual_rev(self.tan())
            }

            fn try_asin(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                let mag = Magnitude::abs(self.value());

                if mag > 1.0 {
                    return Err(Error::OutsideDomain);
                }

                if mag == 1.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_dual_rev(self.asin())
            }

            fn try_acos(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                let mag = Magnitude::abs(self.value());

                if mag > 1.0 {
                    return Err(Error::OutsideDomain);
                }

                if mag == 1.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_dual_rev(self.acos())
            }

            fn try_atan(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.atan())
            }

            fn try_sinh(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.sinh())
            }

            fn try_cosh(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.cosh())
            }

            fn try_tanh(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.tanh())
            }

            fn try_asinh(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.asinh())
            }

            fn try_acosh(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if self.value() < 1.0 {
                    return Err(Error::OutsideDomain);
                }

                if self.value() == 1.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_dual_rev(self.acosh())
            }

            fn try_atanh(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if Magnitude::abs(self.value()) >= 1.0 {
                    return Err(Error::OutsideDomain);
                }

                check_dual_rev(self.atanh())
            }
        }
    };
}

impl_checked_dual_rev!(f32);
impl_checked_dual_rev!(f64);

/// Primal value, canonical-SI gradient, and Hessian-vector product `H(state) · v`
/// computed in a single Forward-over-Reverse pass over a typed [`QuantitySpace`].
#[must_use]
pub struct TypedHessianVectorProduct<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> {
    /// Model output `f(state)` evaluated at the expansion point.
    pub value: Y,
    /// Gradient vector `∇f(state)` in canonical SI coordinates.
    pub gradient_si: S::Array<S::Scalar>,
    /// Hessian-vector product `H(state) · direction` in canonical SI coordinates.
    pub product_si: S::Array<S::Scalar>,
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> Clone
    for TypedHessianVectorProduct<S, Y>
{
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> Copy for TypedHessianVectorProduct<S, Y> {}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar> + PartialEq> PartialEq
    for TypedHessianVectorProduct<S, Y>
{
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
            && self.gradient_si.as_ref() == other.gradient_si.as_ref()
            && self.product_si.as_ref() == other.product_si.as_ref()
    }
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar> + fmt::Debug> fmt::Debug
    for TypedHessianVectorProduct<S, Y>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TypedHessianVectorProduct")
            .field("value", &self.value)
            .field("gradient_si", &self.gradient_si.as_ref())
            .field("product_si", &self.product_si.as_ref())
            .finish()
    }
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> TypedHessianVectorProduct<S, Y> {
    /// First-order directional derivative `∇f(state) · dx`, typed as `Y`.
    #[must_use]
    pub fn directional_derivative(&self, dx: S) -> Y {
        let dx_coords = dx.into_coordinates();
        let mut sum = S::Scalar::zero();

        for (&g, &d) in self.gradient_si.as_ref().iter().zip(dx_coords.as_ref()) {
            sum += g * d;
        }

        Y::from_si(sum)
    }

    /// Second-order curvature `uᵀ (H(state) · direction)`, typed as `Y`.
    #[must_use]
    pub fn curvature(&self, u: S) -> Y {
        let u_coords = u.into_coordinates();
        let mut sum = S::Scalar::zero();

        for (&p, &ui) in self.product_si.as_ref().iter().zip(u_coords.as_ref()) {
            sum += p * ui;
        }

        Y::from_si(sum)
    }
}

/// Primal value, gradient vector, and Hessian-vector product `H(x) · v` for a
/// runtime-sized scalar model over `&[F]`.
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct DynamicHessianVectorProduct<F> {
    /// Model output `f(state)` evaluated at the expansion point.
    pub value: F,
    /// Gradient vector `∇f(state)` of length `dim`.
    pub gradient: Vec<F>,
    /// Hessian-vector product `H(state) · direction` of length `dim`.
    pub product: Vec<F>,
}

impl<F: RealScalar> DynamicHessianVectorProduct<F> {
    /// Input space dimension.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.product.len()
    }
}

/// Compute the value, gradient, and exact symmetric Hessian of a scalar physical model
/// over a [`QuantitySpace`] `S` in `S::DIMENSION` Forward-over-Reverse passes (compared
/// to `N * (N + 1) / 2` for pure forward [`HyperDual`]).
///
/// # Errors
///
/// Returns [`Error::EmptySpace`] if `S::DIMENSION == 0`, [`Error::NonFinite`] if
/// any input coordinate, primal output, gradient entry, or Hessian entry is non-finite,
/// or [`Error::InconsistentModel`] if the primal output differs across passes.
pub fn hessian_forward_over_reverse<S, Y>(
    model: impl for<'t> Fn(
        &'t DualReverseTape<S::Scalar>,
        S::Array<DualRevVar<'t, S::Scalar>>,
    ) -> DualRevVar<'t, S::Scalar>,
    state: S,
) -> Result<TypedHessian<S, Y>, Error>
where
    S: QuantitySpace,
    Y: Coordinate<Scalar = S::Scalar>,
{
    try_hessian_forward_over_reverse(
        |tape, x| Ok::<_, core::convert::Infallible>(model(tape, x)),
        state,
    )
    .map_err(LinearizationError::into_differentiation)
}

/// Fallible version of [`hessian_forward_over_reverse`], preserving the model's error type.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `S::DIMENSION == 0`, any input,
/// output, gradient, or Hessian entry is non-finite, or primal outputs disagree
/// across passes.
pub fn try_hessian_forward_over_reverse<S, Y, E>(
    model: impl for<'t> Fn(
        &'t DualReverseTape<S::Scalar>,
        S::Array<DualRevVar<'t, S::Scalar>>,
    ) -> Result<DualRevVar<'t, S::Scalar>, E>,
    state: S,
) -> Result<TypedHessian<S, Y>, LinearizationError<E>>
where
    S: QuantitySpace,
    Y: Coordinate<Scalar = S::Scalar>,
{
    let dim = S::DIMENSION;

    if dim == 0 {
        return Err(Error::EmptySpace.into());
    }

    let coords = state.into_coordinates();

    if !coords.as_ref().iter().all(|x| x.is_finite()) {
        return Err(Error::NonFinite.into());
    }

    let tape = DualReverseTape::<S::Scalar>::with_capacity(dim.saturating_mul(8));
    let mut adjoints: Vec<ScalarDual<S::Scalar>> = Vec::with_capacity(dim.saturating_mul(8));
    let mut primal: Option<S::Scalar> = None;
    let mut gradient_si = S::splat(S::Scalar::zero());
    let mut hessian_si = S::splat(S::splat(S::Scalar::zero()));

    for col in 0..dim {
        tape.reset();

        let first_tan = if col == 0 {
            S::Scalar::one()
        } else {
            S::Scalar::zero()
        };
        let first = tape.var(coords.as_ref()[0], first_tan);
        let mut vars = S::splat(first);

        for (i, (slot, &coord)) in vars
            .as_mut()
            .iter_mut()
            .zip(coords.as_ref())
            .enumerate()
            .skip(1)
        {
            let tan = if i == col {
                S::Scalar::one()
            } else {
                S::Scalar::zero()
            };
            *slot = tape.var(coord, tan);
        }

        let output = model(&tape, vars).map_err(LinearizationError::Model)?;

        if !output.is_finite() {
            return Err(Error::NonFinite.into());
        }

        if let Some(prev) = primal {
            if output.value() != prev {
                return Err(Error::InconsistentModel.into());
            }
        } else {
            primal = Some(output.value());
        }

        let needed = tape.len();

        if needed < dim {
            return Err(Error::NonFinite.into());
        }

        if adjoints.len() < needed {
            adjoints.resize(needed, ScalarDual::ZERO);
        }

        tape.backward_into(output, &mut adjoints)
            .map_err(|_| Error::NonFinite)?;

        for (row, &adj) in adjoints[..dim].iter().enumerate() {
            if !adj.value.is_finite() || !adj.tangent.is_finite() {
                return Err(Error::NonFinite.into());
            }

            if col == 0 {
                gradient_si.as_mut()[row] = adj.value;
            }

            hessian_si.as_mut()[row].as_mut()[col] = adj.tangent;
        }
    }

    let half = S::Scalar::from_f64(0.5);

    for i in 0..dim {
        for j in (i + 1)..dim {
            let sym =
                half * (hessian_si.as_ref()[i].as_ref()[j] + hessian_si.as_ref()[j].as_ref()[i]);
            hessian_si.as_mut()[i].as_mut()[j] = sym;
            hessian_si.as_mut()[j].as_mut()[i] = sym;
        }
    }

    Ok(TypedHessian {
        value: Y::from_si(primal.ok_or(Error::EmptySpace)?),
        gradient_si,
        hessian_si,
        evaluations: dim,
    })
}

#[inline(never)]
fn run_for_pass_stack<const CAP: usize, F: RealScalar, E>(
    tape: &DualReverseTape<F>,
    adjoints: &mut Vec<ScalarDual<F>>,
    state: &[F],
    col: usize,
    model: &impl for<'t> Fn(&[DualRevVar<'t, F>]) -> Result<DualRevVar<'t, F>, E>,
) -> Result<F, LinearizationError<E>> {
    tape.reset();

    let dummy = tape.constant(F::zero());
    tape.reset();

    let mut vars = [dummy; CAP];
    let active = &mut vars[..state.len()];

    for (i, (slot, &x)) in active.iter_mut().zip(state).enumerate() {
        let tan = if i == col { F::one() } else { F::zero() };
        *slot = tape.var(x, tan);
    }

    let output = model(active).map_err(LinearizationError::Model)?;

    if !output.is_finite() {
        return Err(Error::NonFinite.into());
    }

    let needed = tape.len();

    if needed < state.len() {
        return Err(Error::NonFinite.into());
    }

    if adjoints.len() < needed {
        adjoints.resize(needed, ScalarDual::ZERO);
    }

    tape.backward_into(output, adjoints)
        .map_err(|_| Error::NonFinite)?;

    Ok(output.value())
}

fn run_for_pass_vec<F: RealScalar, E>(
    tape: &DualReverseTape<F>,
    adjoints: &mut Vec<ScalarDual<F>>,
    state: &[F],
    col: usize,
    model: &impl for<'t> Fn(&[DualRevVar<'t, F>]) -> Result<DualRevVar<'t, F>, E>,
) -> Result<F, LinearizationError<E>> {
    tape.reset();

    let mut vars = Vec::with_capacity(state.len());

    for (i, &x) in state.iter().enumerate() {
        let tan = if i == col { F::one() } else { F::zero() };
        vars.push(tape.var(x, tan));
    }

    let output = model(&vars).map_err(LinearizationError::Model)?;

    if !output.is_finite() {
        return Err(Error::NonFinite.into());
    }

    let needed = tape.len();

    if needed < state.len() {
        return Err(Error::NonFinite.into());
    }

    if adjoints.len() < needed {
        adjoints.resize(needed, ScalarDual::ZERO);
    }

    tape.backward_into(output, adjoints)
        .map_err(|_| Error::NonFinite)?;

    Ok(output.value())
}

/// Compute the value, gradient, and exact symmetric Hessian of a runtime-sized
/// scalar model `f(&[DualRevVar<F>]) -> DualRevVar<F>` in `state.len()`
/// Forward-over-Reverse passes (instead of `n * (n + 1) / 2`).
///
/// # Errors
///
/// Returns [`Error::EmptySpace`] if `state` is empty, [`Error::NonFinite`] if
/// any input, primal output, gradient entry, or Hessian entry is non-finite, or
/// [`Error::InconsistentModel`] if the primal value changes across passes.
pub fn hessian_forward_over_reverse_dynamic<F: RealScalar>(
    model: impl for<'t> Fn(&[DualRevVar<'t, F>]) -> DualRevVar<'t, F>,
    state: &[F],
) -> Result<DynamicHessian<F>, Error> {
    try_hessian_forward_over_reverse_dynamic(
        |x| Ok::<_, core::convert::Infallible>(model(x)),
        state,
    )
    .map_err(LinearizationError::into_differentiation)
}

/// Fallible runtime-sized Forward-over-Reverse `O(N)` Hessian computation over `&[F]`.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `state` is empty, any input,
/// primal output, gradient entry, or Hessian entry is non-finite, or primal
/// outputs disagree across passes.
pub fn try_hessian_forward_over_reverse_dynamic<F: RealScalar, E>(
    model: impl for<'t> Fn(&[DualRevVar<'t, F>]) -> Result<DualRevVar<'t, F>, E>,
    state: &[F],
) -> Result<DynamicHessian<F>, LinearizationError<E>> {
    let dim = state.len();

    if dim == 0 {
        return Err(Error::EmptySpace.into());
    }

    if !state.iter().all(|x| x.is_finite()) {
        return Err(Error::NonFinite.into());
    }

    let tape = DualReverseTape::<F>::with_capacity(dim.saturating_mul(8));
    let mut adjoints: Vec<ScalarDual<F>> = Vec::with_capacity(dim.saturating_mul(8));
    let mut gradient = vec![F::zero(); dim];
    let mut hessian = vec![F::zero(); dim * dim];
    let mut primal: Option<F> = None;

    for col in 0..dim {
        let out_val = if dim <= 32 {
            run_for_pass_stack::<32, F, E>(&tape, &mut adjoints, state, col, &model)?
        } else if dim <= 128 {
            run_for_pass_stack::<128, F, E>(&tape, &mut adjoints, state, col, &model)?
        } else if dim <= 512 {
            run_for_pass_stack::<512, F, E>(&tape, &mut adjoints, state, col, &model)?
        } else {
            run_for_pass_vec(&tape, &mut adjoints, state, col, &model)?
        };

        if let Some(prev) = primal {
            if out_val != prev {
                return Err(Error::InconsistentModel.into());
            }
        } else {
            primal = Some(out_val);
        }

        for (row, &adj) in adjoints[..dim].iter().enumerate() {
            if !adj.value.is_finite() || !adj.tangent.is_finite() {
                return Err(Error::NonFinite.into());
            }

            if col == 0 {
                gradient[row] = adj.value;
            }

            hessian[row * dim + col] = adj.tangent;
        }
    }

    let half = F::from_f64(0.5);

    for i in 0..dim {
        for j in (i + 1)..dim {
            let sym = half * (hessian[i * dim + j] + hessian[j * dim + i]);
            hessian[i * dim + j] = sym;
            hessian[j * dim + i] = sym;
        }
    }

    Ok(DynamicHessian {
        value: primal.ok_or(Error::EmptySpace)?,
        gradient,
        hessian,
        evaluations: dim,
        dim,
    })
}

/// Compute the primal value, gradient, and exact Hessian-vector product `H(state) · direction`
/// over a typed [`QuantitySpace`] `S` in a single Forward-over-Reverse pass.
///
/// # Errors
///
/// Returns [`Error::EmptySpace`] if `S::DIMENSION == 0`, or [`Error::NonFinite`] if
/// any input coordinate, direction coordinate, primal output, gradient entry, or
/// Hessian-vector product entry is non-finite.
pub fn hvp<S, Y>(
    model: impl for<'t> FnOnce(
        &'t DualReverseTape<S::Scalar>,
        S::Array<DualRevVar<'t, S::Scalar>>,
    ) -> DualRevVar<'t, S::Scalar>,
    state: S,
    direction: S,
) -> Result<TypedHessianVectorProduct<S, Y>, Error>
where
    S: QuantitySpace,
    Y: Coordinate<Scalar = S::Scalar>,
{
    try_hvp(
        |tape, x| Ok::<_, core::convert::Infallible>(model(tape, x)),
        state,
        direction,
    )
    .map_err(LinearizationError::into_differentiation)
}

/// Fallible single-pass typed Hessian-vector product `H(state) · direction`.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `S::DIMENSION == 0` or any input,
/// direction, primal output, gradient entry, or HVP entry is non-finite.
pub fn try_hvp<S, Y, E>(
    model: impl for<'t> FnOnce(
        &'t DualReverseTape<S::Scalar>,
        S::Array<DualRevVar<'t, S::Scalar>>,
    ) -> Result<DualRevVar<'t, S::Scalar>, E>,
    state: S,
    direction: S,
) -> Result<TypedHessianVectorProduct<S, Y>, LinearizationError<E>>
where
    S: QuantitySpace,
    Y: Coordinate<Scalar = S::Scalar>,
{
    let dim = S::DIMENSION;

    if dim == 0 {
        return Err(Error::EmptySpace.into());
    }

    let coords = state.into_coordinates();
    let dir_coords = direction.into_coordinates();

    if !coords.as_ref().iter().all(|x| x.is_finite())
        || !dir_coords.as_ref().iter().all(|d| d.is_finite())
    {
        return Err(Error::NonFinite.into());
    }

    let tape = DualReverseTape::<S::Scalar>::with_capacity(dim.saturating_mul(8));
    let first = tape.var(coords.as_ref()[0], dir_coords.as_ref()[0]);
    let mut vars = S::splat(first);

    for (slot, (&coord, &dir)) in vars
        .as_mut()
        .iter_mut()
        .zip(coords.as_ref().iter().zip(dir_coords.as_ref()))
        .skip(1)
    {
        *slot = tape.var(coord, dir);
    }

    let output = model(&tape, vars).map_err(LinearizationError::Model)?;

    if !output.is_finite() {
        return Err(Error::NonFinite.into());
    }

    let needed = tape.len();

    if needed < dim {
        return Err(Error::NonFinite.into());
    }

    let mut adjoints = vec![ScalarDual::ZERO; needed];

    tape.backward_into(output, &mut adjoints)
        .map_err(|_| Error::NonFinite)?;

    let mut gradient_si = S::splat(S::Scalar::zero());
    let mut product_si = S::splat(S::Scalar::zero());

    for (i, &adj) in adjoints[..dim].iter().enumerate() {
        if !adj.value.is_finite() || !adj.tangent.is_finite() {
            return Err(Error::NonFinite.into());
        }

        gradient_si.as_mut()[i] = adj.value;
        product_si.as_mut()[i] = adj.tangent;
    }

    Ok(TypedHessianVectorProduct {
        value: Y::from_si(output.value()),
        gradient_si,
        product_si,
    })
}

/// Compute the primal value, gradient, and exact Hessian-vector product `H(state) · direction`
/// for a runtime-sized scalar model in a single Forward-over-Reverse pass.
///
/// # Errors
///
/// Returns [`Error::InvalidStep`] if `state.len() != direction.len()`,
/// [`Error::EmptySpace`] if `state` is empty, or [`Error::NonFinite`] if any
/// input, direction, primal output, gradient entry, or HVP entry is non-finite.
pub fn hvp_dynamic<F: RealScalar>(
    model: impl for<'t> FnOnce(&[DualRevVar<'t, F>]) -> DualRevVar<'t, F>,
    state: &[F],
    direction: &[F],
) -> Result<DynamicHessianVectorProduct<F>, Error> {
    try_hvp_dynamic(
        |x| Ok::<_, core::convert::Infallible>(model(x)),
        state,
        direction,
    )
    .map_err(LinearizationError::into_differentiation)
}

/// Fallible single-pass runtime-sized Hessian-vector product `H(state) · direction`.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `state.len() != direction.len()`,
/// `state` is empty, or any input, direction, primal output, gradient entry, or
/// HVP entry is non-finite.
pub fn try_hvp_dynamic<F: RealScalar, E>(
    model: impl for<'t> FnOnce(&[DualRevVar<'t, F>]) -> Result<DualRevVar<'t, F>, E>,
    state: &[F],
    direction: &[F],
) -> Result<DynamicHessianVectorProduct<F>, LinearizationError<E>> {
    if state.len() != direction.len() {
        return Err(Error::InvalidStep.into());
    }

    let dim = state.len();

    if dim == 0 {
        return Err(Error::EmptySpace.into());
    }

    if !state.iter().all(|x| x.is_finite()) || !direction.iter().all(|d| d.is_finite()) {
        return Err(Error::NonFinite.into());
    }

    let tape = DualReverseTape::<F>::with_capacity(dim.saturating_mul(8));
    let mut vars = Vec::with_capacity(dim);

    for (&x, &v) in state.iter().zip(direction) {
        vars.push(tape.var(x, v));
    }

    let output = model(&vars).map_err(LinearizationError::Model)?;

    if !output.is_finite() {
        return Err(Error::NonFinite.into());
    }

    let needed = tape.len();

    if needed < dim {
        return Err(Error::NonFinite.into());
    }

    let mut adjoints = vec![ScalarDual::ZERO; needed];

    tape.backward_into(output, &mut adjoints)
        .map_err(|_| Error::NonFinite)?;

    let mut gradient = Vec::with_capacity(dim);
    let mut product = Vec::with_capacity(dim);

    for &adj in &adjoints[..dim] {
        if !adj.value.is_finite() || !adj.tangent.is_finite() {
            return Err(Error::NonFinite.into());
        }

        gradient.push(adj.value);
        product.push(adj.tangent);
    }

    Ok(DynamicHessianVectorProduct {
        value: output.value(),
        gradient,
        product,
    })
}
