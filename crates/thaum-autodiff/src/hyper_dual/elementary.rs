use thaum::{Elementary, Float, Magnitude, One, Zero};

use super::HyperDual;

impl<F: Float> HyperDual<F> {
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
