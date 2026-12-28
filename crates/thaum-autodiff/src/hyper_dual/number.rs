use core::fmt::{self, Display};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use thaum::{Arithmetic, Conjugate, Field, Float, Magnitude, One, Zero};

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

    /// Return `true` if all four components are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.value.is_finite()
            && self.eps1.is_finite()
            && self.eps2.is_finite()
            && self.eps12.is_finite()
    }
}
