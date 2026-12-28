use super::helpers::{int_interval, point_or_entire, split_coeff};
use super::multi_enclosure::MultiCore;
use crate::{EnclosureError, EnclosureScalar, Interval};

impl<F: EnclosureScalar, const V: usize> MultiCore<F, V> {
    /// Split `self` around `c0 = mid(self.enclosure())`, returning
    /// `(c0_iv, delta, delta_enc)` satisfying `self == c0 + delta` strictly in ℝ.
    fn split_centered(
        &self,
        x_enc: Interval<F>,
    ) -> Result<(Interval<F>, Self, Interval<F>), EnclosureError> {
        let center = x_enc.midpoint().unwrap_or(self.c0);
        let c0_iv = Interval::point(center)?;
        let (d0, d0_rem) = split_coeff(point_or_entire(self.c0) - c0_iv);

        let delta = Self {
            c0: d0,
            linear: self.linear,
            quad: self.quad,
            remainder: self.remainder + d0_rem,
        };

        let delta_enc = delta.enclosure().intersection(x_enc - c0_iv);

        Ok((c0_iv, delta, delta_enc))
    }

    /// Compose 2nd-order expansion `a0 + a1 * delta + a2 * delta^2 + lagrange_rem`.
    fn compose_quadratic(
        delta: Self,
        a0: Interval<F>,
        a1: Interval<F>,
        a2: Interval<F>,
        lagrange_rem: Interval<F>,
    ) -> Self {
        let delta_sq = delta.square();
        let mut out = Self::from_interval(a0)
            .add(delta.scale_interval(a1))
            .add(delta_sq.scale_interval(a2));
        out.remainder += lagrange_rem;
        out
    }

    pub(super) fn recip(self) -> Result<Self, EnclosureError> {
        let x_enc = self.enclosure();

        if x_enc.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if x_enc.contains_zero() || !x_enc.is_bounded() {
            return Err(EnclosureError::DivisionByZero);
        }

        let (c0, delta, delta_enc) = self.split_centered(x_enc)?;

        if c0.contains_zero() {
            return Err(EnclosureError::DivisionByZero);
        }

        // Exact identity: 1/(c0 + d) = 1/c0 - d/c0^2 + d^2/c0^3 - d^3 / (c0^3 * (c0 + d)).
        let inv_c0 = Interval::ONE.checked_div(c0)?;
        let inv_c0_sq = inv_c0 * inv_c0;
        let inv_c0_cube = inv_c0_sq * inv_c0;
        let inv_x = Interval::ONE.checked_div(x_enc)?;
        let lagrange = -(inv_c0_cube * inv_x * delta_enc.powi(3)?);

        Ok(Self::compose_quadratic(
            delta,
            inv_c0,
            -inv_c0_sq,
            inv_c0_cube,
            lagrange,
        ))
    }

    pub(super) fn checked_div(self, rhs: Self) -> Result<Self, EnclosureError> {
        Ok(self.mul(rhs.recip()?))
    }

    pub(super) fn sqrt(self) -> Result<Self, EnclosureError> {
        let x_enc = self.enclosure();

        if x_enc.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if !x_enc.is_bounded() || x_enc.contains_zero() || x_enc.sqrt().is_err() {
            return Err(EnclosureError::OutsideDomain);
        }

        let (c0, delta, delta_enc) = self.split_centered(x_enc)?;
        let sqrt_c0 = c0.sqrt()?;
        let inv_c0 = Interval::ONE.checked_div(c0)?;

        // sqrt(c0 + d) = sqrt(c0) + (1/2) c0^(-1/2) d - (1/8) c0^(-3/2) d^2 + (1/16) xi^(-5/2) d^3.
        let a0 = sqrt_c0;
        let a1 = (sqrt_c0 * inv_c0).checked_div(int_interval::<F>(2))?;
        let a2 = -(sqrt_c0 * inv_c0 * inv_c0).checked_div(int_interval::<F>(8))?;

        let sqrt_x = x_enc.sqrt()?;
        let inv_x = Interval::ONE.checked_div(x_enc)?;
        let lagrange =
            (sqrt_x * inv_x.powi(3)? * delta_enc.powi(3)?).checked_div(int_interval::<F>(16))?;

        Ok(Self::compose_quadratic(delta, a0, a1, a2, lagrange))
    }

    pub(super) fn exp(self) -> Result<Self, EnclosureError> {
        let x_enc = self.enclosure();

        if x_enc.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if !x_enc.is_bounded() {
            return Ok(Self::from_interval(x_enc.exp()));
        }

        let (c0, delta, delta_enc) = self.split_centered(x_enc)?;
        let exp_c0 = c0.exp();

        let a0 = exp_c0;
        let a1 = exp_c0;
        let a2 = exp_c0.checked_div(int_interval::<F>(2))?;
        let lagrange = x_enc.exp().checked_div(int_interval::<F>(6))? * delta_enc.powi(3)?;

        Ok(Self::compose_quadratic(delta, a0, a1, a2, lagrange))
    }

    pub(super) fn ln(self) -> Result<Self, EnclosureError> {
        let x_enc = self.enclosure();

        if x_enc.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if !x_enc.is_bounded() || x_enc.contains_zero() || x_enc.sqrt().is_err() {
            return Err(EnclosureError::OutsideDomain);
        }

        let (c0, delta, delta_enc) = self.split_centered(x_enc)?;
        let ln_c0 = c0.ln()?;
        let inv_c0 = Interval::ONE.checked_div(c0)?;
        let inv_c0_sq = inv_c0 * inv_c0;

        // Exact MVT integral remainder: ln(c0 + d) = ln(c0) + d/c0 - d^2/(2 c0^2) + d^3/(3 c0^2 xi).
        let a0 = ln_c0;
        let a1 = inv_c0;
        let a2 = -inv_c0_sq.checked_div(int_interval::<F>(2))?;
        let inv_x = Interval::ONE.checked_div(x_enc)?;
        let lagrange =
            (inv_c0_sq * inv_x * delta_enc.powi(3)?).checked_div(int_interval::<F>(3))?;

        Ok(Self::compose_quadratic(delta, a0, a1, a2, lagrange))
    }

    pub(super) fn trig(self, is_cos: bool) -> Result<Self, EnclosureError> {
        let x_enc = self.enclosure();

        if x_enc.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if !x_enc.is_bounded() {
            let enclosed = if is_cos { x_enc.cos() } else { x_enc.sin() };
            return Ok(Self::from_interval(enclosed));
        }

        let (c0, delta, delta_enc) = self.split_centered(x_enc)?;
        let s0 = c0.sin();
        let k0 = c0.cos();
        let two = int_interval::<F>(2);
        let six = int_interval::<F>(6);

        let (a0, a1, a2, deriv3) = if is_cos {
            (k0, -s0, (-k0).checked_div(two)?, x_enc.sin())
        } else {
            (s0, k0, (-s0).checked_div(two)?, -x_enc.cos())
        };

        let lagrange = deriv3.checked_div(six)? * delta_enc.powi(3)?;

        Ok(Self::compose_quadratic(delta, a0, a1, a2, lagrange))
    }
}
