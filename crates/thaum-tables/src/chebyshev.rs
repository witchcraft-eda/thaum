//! Typed Chebyshev polynomial approximation over physical intervals.

use alloc::vec;
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::ops::Mul;

use broomstick_core::poly::{chebyshev_eval, chebyshev_eval_with_deriv};
use broomstick_core::{Arithmetic, Float, Scaled};
use broomstick_interpolation::{Boundary, Error};
use broomstick_sum::Accumulator;
use thaum::Coordinate;
use thaum::conversion::LinearScale;
#[cfg(feature = "autodiff")]
use thaum::differentiation::Dual;

use crate::{Slope, Value, reconstruct_value, slope_from_native};

#[inline]
fn validate_domain<X: Value>(lower: X, upper: X) -> Result<(f64, f64), Error> {
    let a = lower.sample_value();
    let b = upper.sample_value();

    if !a.is_finite() {
        return Err(Error::NonFiniteKnot { axis: 0, index: 0 });
    }

    if !b.is_finite() {
        return Err(Error::NonFiniteKnot { axis: 0, index: 1 });
    }

    if b <= a {
        return Err(Error::NonIncreasing { axis: 0, index: 1 });
    }

    if !(b - a).is_finite() {
        return Err(Error::AxisTooWide { axis: 0 });
    }

    Ok((a, b))
}

#[inline]
fn unit_node(j: usize, count: usize) -> f64 {
    if j == 0 {
        -1.0
    } else if j + 1 == count {
        1.0
    } else if 2 * j == count - 1 {
        0.0
    } else {
        -Float::cos_pi((j as f64) / ((count - 1) as f64))
    }
}

#[inline]
fn map_from_unit(a: f64, b: f64, u: f64) -> f64 {
    let mid = Float::midpoint(a, b);
    let half = 0.5 * (b - a);

    Float::clamp(Arithmetic::mul_add(u, half, mid), a, b)
}

#[inline]
fn map_to_unit(a: f64, b: f64, x: f64) -> f64 {
    if x == a {
        -1.0
    } else if x == b {
        1.0
    } else {
        Float::clamp(((x - a) - (b - x)) / (b - a), -1.0, 1.0)
    }
}

#[inline]
fn rem_euclid_positive(x: f64, span: f64) -> f64 {
    let r = x % span;

    if r < 0.0 { r + span } else { r }
}

fn wrap_periodic(a: f64, b: f64, x: f64) -> Result<f64, Error> {
    if x == b {
        return Ok(a);
    }

    let span = b - a;
    let phase = rem_euclid_positive(x, span) - rem_euclid_positive(a, span);
    let wrapped = a + rem_euclid_positive(phase, span);

    if !wrapped.is_finite() {
        return Err(Error::NonFinite);
    }

    Ok(if wrapped >= b { a } else { wrapped })
}

/// Compute exact DCT-I Chebyshev expansion coefficients `[c_0, ..., c_{n-1}]`
/// from values sampled at ascending Chebyshev-Lobatto nodes `u_j = -cos(pi * j / (n - 1))`.
fn compute_dct1_coefficients(values: &[f64]) -> Result<Vec<f64>, Error> {
    let count = values.len();
    let m = count - 1;
    let m_f = m as f64;
    let period = 2 * (m as u128);
    let mut coefficients = vec![0.0_f64; count];

    for (k, slot) in coefficients.iter_mut().enumerate() {
        // Because u_j = -cos(pi * j / m), T_k(u_j) = (-1)^k * cos(pi * k * j / m).
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let mut acc = Accumulator::<f64>::new();

        for (j, &fj) in values.iter().enumerate() {
            let weight = if j == 0 || j == m { 0.5 } else { 1.0 };
            let rem = (((k as u128) * (j as u128)) % period) as usize;
            let cos_val = Float::cos_pi((rem as f64) / m_f);

            acc.add(weight * fj * cos_val);
        }

        let scale = if k == 0 || k == m {
            1.0 / m_f
        } else {
            2.0 / m_f
        };

        let coeff = sign * scale * acc.total();

        if !coeff.is_finite() {
            return Err(Error::NonFinite);
        }

        *slot = coeff;
    }

    Ok(coefficients)
}

/// Evaluate the Chebyshev antiderivative `P(u) = sum_{k=1}^{N+1} C_k T_k(u)` (with `C_0 = 0`)
/// via zero-allocation Clenshaw recurrence.
#[inline]
fn clenshaw_antideriv(coeffs: &[f64], u: f64) -> f64 {
    let len = coeffs.len();

    if len == 0 {
        return 0.0;
    }

    let two_u = 2.0 * u;
    let mut b_k1 = 0.0_f64;
    let mut b_k2 = 0.0_f64;

    for k in (1..=len).rev() {
        let c_prev = coeffs[k - 1];
        let c_next = if k + 1 < len { coeffs[k + 1] } else { 0.0 };

        let big_c_k = if k == 1 {
            c_prev - 0.5 * c_next
        } else {
            (c_prev - c_next) / (2.0 * (k as f64))
        };

        let b_k = Arithmetic::mul_add(two_u, b_k1, big_c_k - b_k2);
        b_k2 = b_k1;
        b_k1 = b_k;
    }

    Arithmetic::mul_add(u, b_k1, -b_k2)
}

/// Typed Chebyshev polynomial approximant over a physical interval `[lower, upper]`.
///
/// Represents $p(x) = \sum_{k=0}^{N} c_k T_k(u)$ with $u = \frac{2x - (a + b)}{b - a} \in [-1, 1]$
/// in native [`Value`] coordinates so both linear quantities and affine scales (such as
/// `Temperature` or `Reading`) are preserved without unit drift.
///
/// Sampling, batch evaluation, differentiation, and definite integration allocate no heap memory.
#[derive(Clone, Debug, PartialEq)]
pub struct ChebyshevCurve<X, Y> {
    lower: X,
    upper: X,
    coefficients: Vec<f64>,
    boundary: Boundary,
    _marker: PhantomData<fn(X) -> Y>,
}

impl<X: Value, Y> ChebyshevCurve<X, Y> {
    /// Generate `count >= 2` ascending Chebyshev-Lobatto nodes on `[lower, upper]`:
    ///
    /// $$u_j = -\cos\!\left(\frac{\pi j}{\text{count} - 1}\right), \quad j = 0, \dots, \text{count} - 1.$$
    ///
    /// # Errors
    ///
    /// Returns [`Error::TooFewKnots`] if `count < 2`, [`Error::NonFiniteKnot`] or
    /// [`Error::NonIncreasing`] or [`Error::AxisTooWide`] for invalid bounds, or
    /// [`Error::NonFinite`] / [`Error::Outside`] if an interior node cannot be reconstructed as `X`.
    pub fn nodes(lower: X, upper: X, count: usize) -> Result<Vec<X>, Error> {
        if count < 2 {
            return Err(Error::TooFewKnots { axis: 0, count });
        }

        let (a, b) = validate_domain(lower, upper)?;
        let mut xs = Vec::with_capacity(count);

        for j in 0..count {
            let x = if j == 0 {
                lower
            } else if j + 1 == count {
                upper
            } else {
                reconstruct_value(map_from_unit(a, b, unit_node(j, count)))?
            };

            xs.push(x);
        }

        Ok(xs)
    }
}

impl<X: Value, Y: Value> ChebyshevCurve<X, Y> {
    /// Sample `f` at `degree + 1` Chebyshev-Lobatto nodes on `[lower, upper]` and compute
    /// exact DCT-I Chebyshev coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`Error::TooFewKnots`] if `degree == 0`, [`Error::Shape`] if `degree + 1`
    /// overflows `usize`, domain validation errors for `[lower, upper]`, [`Error::NonFiniteSample`]
    /// if `f` produces a non-finite value, or [`Error::NonFinite`] if a coefficient overflows.
    pub fn from_function(
        lower: X,
        upper: X,
        degree: usize,
        mut f: impl FnMut(X) -> Y,
    ) -> Result<Self, Error> {
        if degree < 1 {
            return Err(Error::TooFewKnots { axis: 0, count: 1 });
        }

        let count = degree.checked_add(1).ok_or(Error::Shape)?;
        let xs = Self::nodes(lower, upper, count)?;
        let mut raw_values = Vec::with_capacity(count);

        for (index, x) in xs.into_iter().enumerate() {
            let y = f(x).sample_value();

            if !y.is_finite() {
                return Err(Error::NonFiniteSample { index });
            }

            raw_values.push(y);
        }

        let coefficients = compute_dct1_coefficients(&raw_values)?;

        Ok(Self {
            lower,
            upper,
            coefficients,
            boundary: Boundary::Reject,
            _marker: PhantomData,
        })
    }

    /// Construct a Chebyshev approximant from values sampled at the `values.len()` ascending
    /// Chebyshev-Lobatto nodes returned by [`Self::nodes`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::TooFewKnots`] if `values.len() < 2`, domain validation errors for
    /// `[lower, upper]`, [`Error::NonFiniteSample`] if any sample is non-finite, or
    /// [`Error::NonFinite`] if any computed coefficient is non-finite.
    pub fn from_samples(lower: X, upper: X, values: &[Y]) -> Result<Self, Error> {
        if values.len() < 2 {
            return Err(Error::TooFewKnots {
                axis: 0,
                count: values.len(),
            });
        }

        validate_domain(lower, upper)?;

        let mut raw_values = Vec::with_capacity(values.len());

        for (index, &y) in values.iter().enumerate() {
            let raw = y.sample_value();

            if !raw.is_finite() {
                return Err(Error::NonFiniteSample { index });
            }

            raw_values.push(raw);
        }

        let coefficients = compute_dct1_coefficients(&raw_values)?;

        Ok(Self {
            lower,
            upper,
            coefficients,
            boundary: Boundary::Reject,
            _marker: PhantomData,
        })
    }

    /// Construct directly from native-coordinate Chebyshev coefficients `[c_0, ..., c_N]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::TooFewKnots`] if `coefficients` is empty, domain validation errors for
    /// `[lower, upper]`, or [`Error::NonFiniteSample`] if any coefficient is non-finite.
    pub fn from_coefficients(lower: X, upper: X, coefficients: Vec<f64>) -> Result<Self, Error> {
        if coefficients.is_empty() {
            return Err(Error::TooFewKnots { axis: 0, count: 0 });
        }

        validate_domain(lower, upper)?;

        if let Some(index) = coefficients.iter().position(|c| !c.is_finite()) {
            return Err(Error::NonFiniteSample { index });
        }

        Ok(Self {
            lower,
            upper,
            coefficients,
            boundary: Boundary::Reject,
            _marker: PhantomData,
        })
    }

    /// Configure the out-of-domain [`Boundary`] policy (default is [`Boundary::Reject`]).
    #[must_use]
    #[inline]
    pub fn with_boundary(mut self, boundary: Boundary) -> Self {
        self.boundary = boundary;
        self
    }

    /// Inclusive `(lower, upper)` domain of the Chebyshev approximation.
    #[inline]
    pub fn domain(&self) -> (X, X) {
        (self.lower, self.upper)
    }

    /// Polynomial degree `N` of the Chebyshev expansion (`coefficients.len() - 1`).
    #[inline]
    pub fn degree(&self) -> usize {
        self.coefficients.len() - 1
    }

    /// Borrow the native-coordinate Chebyshev coefficients `[c_0, ..., c_N]`.
    #[inline]
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    /// Active out-of-domain [`Boundary`] policy.
    #[inline]
    pub fn boundary(&self) -> Boundary {
        self.boundary
    }

    fn eval_raw(&self, x_raw: f64) -> Result<f64, Error> {
        if !x_raw.is_finite() {
            return Err(Error::NonFinite);
        }

        let a = self.lower.sample_value();
        let b = self.upper.sample_value();

        if x_raw < a || x_raw > b {
            match self.boundary {
                Boundary::Reject => return Err(Error::Outside),
                Boundary::Clamp => {
                    let u = if x_raw < a { -1.0 } else { 1.0 };

                    return Ok(chebyshev_eval(&self.coefficients, u));
                }
                Boundary::Linear => {
                    let (endpoint, u) = if x_raw < a { (a, -1.0) } else { (b, 1.0) };
                    let (val, deriv_u) = chebyshev_eval_with_deriv(&self.coefficients, u);
                    let slope = deriv_u * (2.0 / (b - a));
                    let offset = x_raw - endpoint;

                    let extrapolated = if offset.is_finite() {
                        Arithmetic::mul_add(offset, slope, val)
                    } else {
                        Arithmetic::mul_add(
                            x_raw,
                            slope,
                            Arithmetic::mul_add(-endpoint, slope, val),
                        )
                    };

                    return Ok(extrapolated);
                }
                Boundary::Periodic => {
                    let wrapped = wrap_periodic(a, b, x_raw)?;
                    let u = map_to_unit(a, b, wrapped);

                    return Ok(chebyshev_eval(&self.coefficients, u));
                }
            }
        }

        let u = if x_raw == b && self.boundary == Boundary::Periodic {
            -1.0
        } else {
            map_to_unit(a, b, x_raw)
        };

        Ok(chebyshev_eval(&self.coefficients, u))
    }

    fn deriv_raw(&self, x_raw: f64) -> Result<f64, Error> {
        if !x_raw.is_finite() {
            return Err(Error::NonFinite);
        }

        let a = self.lower.sample_value();
        let b = self.upper.sample_value();
        let inv_half = 2.0 / (b - a);

        if x_raw < a || x_raw > b {
            match self.boundary {
                Boundary::Reject => return Err(Error::Outside),
                Boundary::Clamp => return Ok(0.0),
                Boundary::Linear => {
                    let u = if x_raw < a { -1.0 } else { 1.0 };

                    return Ok(chebyshev_eval_with_deriv(&self.coefficients, u).1 * inv_half);
                }
                Boundary::Periodic => {
                    let wrapped = wrap_periodic(a, b, x_raw)?;
                    let u = map_to_unit(a, b, wrapped);

                    return Ok(chebyshev_eval_with_deriv(&self.coefficients, u).1 * inv_half);
                }
            }
        }

        let u = if x_raw == b && self.boundary == Boundary::Periodic {
            -1.0
        } else {
            map_to_unit(a, b, x_raw)
        };

        Ok(chebyshev_eval_with_deriv(&self.coefficients, u).1 * inv_half)
    }

    fn eval_and_deriv_raw(&self, x_raw: f64) -> Result<(f64, f64), Error> {
        if !x_raw.is_finite() {
            return Err(Error::NonFinite);
        }

        let a = self.lower.sample_value();
        let b = self.upper.sample_value();
        let inv_half = 2.0 / (b - a);

        if x_raw < a || x_raw > b {
            match self.boundary {
                Boundary::Reject => return Err(Error::Outside),
                Boundary::Clamp => {
                    let u = if x_raw < a { -1.0 } else { 1.0 };

                    return Ok((chebyshev_eval(&self.coefficients, u), 0.0));
                }
                Boundary::Linear => {
                    let (endpoint, u) = if x_raw < a { (a, -1.0) } else { (b, 1.0) };
                    let (val, deriv_u) = chebyshev_eval_with_deriv(&self.coefficients, u);
                    let slope = deriv_u * inv_half;
                    let offset = x_raw - endpoint;

                    let extrapolated = if offset.is_finite() {
                        Arithmetic::mul_add(offset, slope, val)
                    } else {
                        Arithmetic::mul_add(
                            x_raw,
                            slope,
                            Arithmetic::mul_add(-endpoint, slope, val),
                        )
                    };

                    return Ok((extrapolated, slope));
                }
                Boundary::Periodic => {
                    let wrapped = wrap_periodic(a, b, x_raw)?;
                    let u = map_to_unit(a, b, wrapped);
                    let (val, deriv_u) = chebyshev_eval_with_deriv(&self.coefficients, u);

                    return Ok((val, deriv_u * inv_half));
                }
            }
        }

        let u = if x_raw == b && self.boundary == Boundary::Periodic {
            -1.0
        } else {
            map_to_unit(a, b, x_raw)
        };
        let (val, deriv_u) = chebyshev_eval_with_deriv(&self.coefficients, u);

        Ok((val, deriv_u * inv_half))
    }

    /// Evaluate the Chebyshev approximation at `x` via zero-allocation Clenshaw recurrence.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x` or the evaluated value is non-finite or overflows `Y`,
    /// or [`Error::Outside`] if `x` lies outside [`Self::domain`] under [`Boundary::Reject`] or
    /// the reconstructed value violates the domain of `Y`.
    pub fn sample(&self, x: X) -> Result<Y, Error> {
        reconstruct_value(self.eval_raw(x.sample_value())?)
    }

    /// Evaluate a batch of coordinates into `out` with zero heap allocation.
    ///
    /// Length mismatches, non-finite inputs, and out-of-domain inputs under
    /// [`Boundary::Reject`] are rejected before writing to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `xs.len() != out.len()`, or any evaluation error
    /// from [`Self::sample`].
    pub fn sample_many_into(&self, xs: &[X], out: &mut [Y]) -> Result<(), Error> {
        if xs.len() != out.len() {
            return Err(Error::SampleCount {
                expected: xs.len(),
                actual: out.len(),
            });
        }

        let a = self.lower.sample_value();
        let b = self.upper.sample_value();

        for &x in xs {
            let raw = x.sample_value();

            if !raw.is_finite() {
                return Err(Error::NonFinite);
            }

            if self.boundary == Boundary::Reject && (raw < a || raw > b) {
                return Err(Error::Outside);
            }
        }

        for (&x, dst) in xs.iter().zip(out.iter_mut()) {
            *dst = self.sample(x)?;
        }

        Ok(())
    }

    /// Evaluate the exact physical derivative at `x` using the Chebyshev derivative recurrence
    /// scaled by `2 / (upper - lower)` and converted into SI [`Slope<X, Y>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x` or the physical derivative is non-finite or overflows,
    /// or [`Error::Outside`] if `x` lies outside [`Self::domain`] under [`Boundary::Reject`].
    pub fn derivative(&self, x: X) -> Result<Slope<X, Y>, Error> {
        slope_from_native::<X, Y>(self.deriv_raw(x.sample_value())?)
    }

    /// Evaluate both value and physical derivative at `x` without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `x`, the evaluated value, or the physical derivative is
    /// non-finite or overflows, or [`Error::Outside`] if `x` lies outside [`Self::domain`] under
    /// [`Boundary::Reject`] or the reconstructed value violates the domain of `Y`.
    pub fn sample_with_slope(&self, x: X) -> Result<(Y, Slope<X, Y>), Error> {
        let (v_raw, d_raw) = self.eval_and_deriv_raw(x.sample_value())?;
        let v = reconstruct_value(v_raw)?;
        let d = slope_from_native::<X, Y>(d_raw)?;

        Ok((v, d))
    }

    /// Propagate a physical input perturbation through the Chebyshev derivative.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if the input, evaluated value, derivative, or propagated
    /// tangent is non-finite, or [`Error::Outside`] if `x.value` lies outside [`Self::domain`]
    /// under [`Boundary::Reject`] or the value violates the domain of `Y`.
    #[cfg(feature = "autodiff")]
    pub fn sample_dual(
        &self,
        x: Dual<X, X::StepQuantity>,
    ) -> Result<Dual<Y, Y::StepQuantity>, Error> {
        let (v, d) = self.sample_with_slope(x.value)?;
        let tangent = d.apply(x.tangent);

        if !tangent.into_si().to_f64().is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(Dual::new(v, tangent))
    }

    #[inline]
    fn integrate_interior(&self, a: f64, b: f64, x0: f64, x1: f64) -> f64 {
        if x0 == x1 {
            return 0.0;
        }

        let u0 = map_to_unit(a, b, x0);
        let u1 = map_to_unit(a, b, x1);

        0.5 * (b - a)
            * (clenshaw_antideriv(&self.coefficients, u1)
                - clenshaw_antideriv(&self.coefficients, u0))
    }

    fn integrate_ascending_native(&self, a: f64, b: f64, x0: f64, x1: f64) -> Result<f64, Error> {
        let total = match self.boundary {
            Boundary::Reject => self.integrate_interior(a, b, x0, x1),
            Boundary::Clamp => {
                let mut acc = 0.0_f64;

                if x0 < a {
                    let right = Float::min(x1, a);
                    acc += chebyshev_eval(&self.coefficients, -1.0) * (right - x0);
                }

                if x0 < b && x1 > a {
                    let left = Float::max(x0, a);
                    let right = Float::min(x1, b);
                    acc += self.integrate_interior(a, b, left, right);
                }

                if x1 > b {
                    let left = Float::max(x0, b);
                    acc += chebyshev_eval(&self.coefficients, 1.0) * (x1 - left);
                }

                acc
            }
            Boundary::Linear => {
                let inv_half = 2.0 / (b - a);
                let mut acc = 0.0_f64;

                if x0 < a {
                    let right = Float::min(x1, a);
                    let (p_a, dp_a_u) = chebyshev_eval_with_deriv(&self.coefficients, -1.0);
                    let dp_a = dp_a_u * inv_half;
                    let mid = Float::midpoint(x0, right);

                    acc += (right - x0) * Arithmetic::mul_add(dp_a, mid - a, p_a);
                }

                if x0 < b && x1 > a {
                    let left = Float::max(x0, a);
                    let right = Float::min(x1, b);
                    acc += self.integrate_interior(a, b, left, right);
                }

                if x1 > b {
                    let left = Float::max(x0, b);
                    let (p_b, dp_b_u) = chebyshev_eval_with_deriv(&self.coefficients, 1.0);
                    let dp_b = dp_b_u * inv_half;
                    let mid = Float::midpoint(left, x1);

                    acc += (x1 - left) * Arithmetic::mul_add(dp_b, mid - b, p_b);
                }

                acc
            }
            Boundary::Periodic => {
                let span = b - a;
                let width = x1 - x0;

                if !width.is_finite() {
                    return Err(Error::NonFinite);
                }

                let full_periods = Float::floor(width / span);
                let full_integral = self.integrate_interior(a, b, a, b);
                let w0 = wrap_periodic(a, b, x0)?;
                let rem = width - full_periods * span;
                let w1 = w0 + rem;

                let partial = if w1 <= b {
                    self.integrate_interior(a, b, w0, w1)
                } else {
                    self.integrate_interior(a, b, w0, b)
                        + self.integrate_interior(a, b, a, Float::min(a + (w1 - b), b))
                };

                Arithmetic::mul_add(full_periods, full_integral, partial)
            }
        };

        if total.is_finite() {
            Ok(total)
        } else {
            Err(Error::NonFinite)
        }
    }

    /// Compute the exact definite integral $\int_{\text{lower}}^{\text{upper}} p(x)\,dx$
    /// using the Chebyshev antiderivative recurrence and physical step-scale conversion.
    ///
    /// Reversed bounds (`lower > upper`) return the negated integral.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if either bound or the integrated result is non-finite,
    /// or [`Error::Outside`] if either bound lies outside [`Self::domain`] under
    /// [`Boundary::Reject`].
    pub fn integral<A>(&self, lower: X, upper: X) -> Result<A, Error>
    where
        X::StepQuantity: Mul<Y::StepQuantity, Output = A>,
        A: Coordinate<Scalar = f64>,
    {
        let a = self.lower.sample_value();
        let b = self.upper.sample_value();
        let lo_raw = lower.sample_value();
        let hi_raw = upper.sample_value();

        if !lo_raw.is_finite() || !hi_raw.is_finite() {
            return Err(Error::NonFinite);
        }

        if self.boundary == Boundary::Reject
            && (lo_raw < a || lo_raw > b || hi_raw < a || hi_raw > b)
        {
            return Err(Error::Outside);
        }

        if lo_raw == hi_raw {
            return Ok(A::from_si(0.0));
        }

        let (sign, x0, x1) = if lo_raw < hi_raw {
            (1.0, lo_raw, hi_raw)
        } else {
            (-1.0, hi_raw, lo_raw)
        };

        let native = sign * self.integrate_ascending_native(a, b, x0, x1)?;

        if !native.is_finite() {
            return Err(Error::NonFinite);
        }

        let mut total = Scaled::new(native);

        for scale in [X::step_scale(), Y::step_scale()] {
            total = match scale {
                LinearScale::Multiply(f) => total.product(Scaled::new(f)),
                LinearScale::Divide(f) => total.quotient(Scaled::new(f)),
            };
        }

        let si = total.rounded();

        if !si.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(A::from_si(si))
    }
}
