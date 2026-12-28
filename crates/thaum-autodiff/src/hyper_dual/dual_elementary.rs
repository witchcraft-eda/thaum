use broomstick_differentiation::Dual as ScalarDual;
use thaum::{Elementary, Float, One, Zero};

use super::dual_tape::{DualRevVar, dual_div, dual_recip};

impl<'t, F: Float> DualRevVar<'t, F> {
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
