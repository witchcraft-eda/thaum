//! Exact standard normal and Student-*t* quantile functions and GUM coverage factors.
//!
//! All special functions (`erf`, scaled `erfcx`, `ln_gamma`, regularized incomplete beta
//! for the Student-*t* CDF) are implemented in pure Rust with full IEEE 754 `f64`
//! precision across the open interval `(0, 1)` and arbitrary positive real degrees of
//! freedom `ν ∈ (0, +∞]`.

use std::f64::consts::{FRAC_2_SQRT_PI, LN_2, PI, SQRT_2};

use crate::UncertaintyError;

const SQRT_PI: f64 = 2.0 / FRAC_2_SQRT_PI;
const LN_PI: f64 = 1.144_729_885_849_400_2;
const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;
const LENTZ_TINY: f64 = 1.0e-300;

/// Compute `(ln(1 + x) - x) / x` without cancellation or underflow for tiny `x`.
fn ln1pmx_div_x(x: f64) -> f64 {
    if x.abs() >= 0.05 {
        return (x.ln_1p() - x) / x;
    }

    // (ln(1 + x) - x) / x = -x * (1/2 - x/3 + x^2/4 - ...)
    let mut sum = 0.0_f64;
    let mut power = -x;

    for k in 2..=32 {
        let term = power / (k as f64);
        sum += term;

        if term.abs() <= f64::EPSILON * sum.abs() {
            break;
        }

        power *= -x;
    }

    sum
}

/// Stirling asymptotic remainder `R(z)` for `ln Gamma(z)` valid for `z >= 12.0`
/// to better than `2e-18` absolute accuracy using exact Bernoulli rationals.
fn stirling_rem(z: f64) -> f64 {
    const C1: f64 = 1.0 / 12.0;
    const C2: f64 = -1.0 / 360.0;
    const C3: f64 = 1.0 / 1260.0;
    const C4: f64 = -1.0 / 1680.0;
    const C5: f64 = 1.0 / 1188.0;
    const C6: f64 = -691.0 / 360_360.0;
    const C7: f64 = 1.0 / 156.0;

    let inv_z = 1.0 / z;
    let inv_z2 = inv_z * inv_z;

    let poly = C7.mul_add(inv_z2, C6);
    let poly = poly.mul_add(inv_z2, C5);
    let poly = poly.mul_add(inv_z2, C4);
    let poly = poly.mul_add(inv_z2, C3);
    let poly = poly.mul_add(inv_z2, C2);
    let poly = poly.mul_add(inv_z2, C1);

    poly * inv_z
}

/// Natural logarithm of the Gamma function `ln Gamma(x)` for `x > 0`.
fn ln_gamma(x: f64) -> f64 {
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }

    let mut z = x;
    let mut log_shift = 0.0_f64;

    if z < 1.0 {
        log_shift = z.ln();
        z += 1.0;
    }

    let mut prod = 1.0_f64;

    while z < 12.0 {
        prod *= z;
        z += 1.0;
    }

    if prod != 1.0 {
        log_shift += prod.ln();
    }

    (z - 0.5) * z.ln() - z + HALF_LN_2PI + stirling_rem(z) - log_shift
}

/// All-positive Kummer hypergeometric series for `erf(x)` on `x >= 0`.
///
/// `erf(x) = (2 / sqrt(pi)) * x * exp(-x^2) * sum_{k>=0} (2 x^2)^k / (2k + 1)!!`
fn erf_series(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }

    let x2 = x * x;
    let two_x2 = 2.0 * x2;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;

    for k in 1..=200 {
        term *= two_x2 / ((2 * k + 1) as f64);
        sum += term;

        if term <= f64::EPSILON * sum {
            break;
        }
    }

    FRAC_2_SQRT_PI * x * (-x2).exp() * sum
}

/// Scaled complementary error function `erfcx(x) = exp(x^2) * erfc(x)` for `x >= 0.8`
/// via the even-contracted Laplace continued fraction (Modified Lentz algorithm).
fn erfcx_cf(x: f64) -> f64 {
    let z = x * x;
    let b0 = z + 0.5;
    let mut f = b0;
    let mut c = b0;
    let mut d = 0.0_f64;

    for m in 1..=300 {
        let mf = m as f64;
        let a_m = -mf * (mf - 0.5);
        let b_m = z + 2.0 * mf + 0.5;

        d = b_m + a_m * d;
        if d.abs() < LENTZ_TINY {
            d = LENTZ_TINY;
        }

        c = b_m + a_m / c;
        if c.abs() < LENTZ_TINY {
            c = LENTZ_TINY;
        }

        d = 1.0 / d;
        let delta = c * d;
        f *= delta;

        if (delta - 1.0).abs() <= f64::EPSILON {
            break;
        }
    }

    x / (SQRT_PI * f)
}

/// Abramowitz & Stegun 26.2.23 rational approximation to `|Phi^{-1}(p)|` for `p in (0, 0.5]`,
/// accurate to better than `4.5e-4` across the entire interval.
fn normal_tail_initial_z(p: f64) -> f64 {
    const C0: f64 = 2.515_517;
    const C1: f64 = 0.802_853;
    const C2: f64 = 0.010_328;
    const D1: f64 = 1.432_788;
    const D2: f64 = 0.189_269;
    const D3: f64 = 0.001_308;

    let t = (-2.0 * p.ln()).sqrt();
    let num = C2.mul_add(t, C1).mul_add(t, C0);
    let den = D3.mul_add(t, D2).mul_add(t, D1).mul_add(t, 1.0);

    (t - num / den).max(0.0)
}

/// Solve `erf(x) = q` for `q in (0, 0.5]` using Halley's third-order method.
fn solve_erf_positive(q: f64) -> f64 {
    let mut x = if q < 1.0e-3 {
        0.5 * SQRT_PI * q
    } else {
        normal_tail_initial_z(0.5 * (1.0 - q)) / SQRT_2
    };

    for _ in 0..8 {
        let diff = erf_series(x) - q;
        let u = 0.5 * SQRT_PI * (x * x).exp() * diff;
        let delta = -u / (1.0 + x * u);
        x += delta;

        if delta.abs() <= 2.0 * f64::EPSILON * x.abs() {
            break;
        }
    }

    x
}

/// Solve `erfc(x) = two_p` for `two_p in (0, 0.5]` using Halley's third-order method.
fn solve_erfc_positive(two_p: f64) -> f64 {
    let p = 0.5 * two_p;
    let mut x = (normal_tail_initial_z(p) / SQRT_2).max(1.0e-6);

    for _ in 0..8 {
        let u = if x < 0.8 {
            let diff = (1.0 - erf_series(x)) - two_p;
            -0.5 * SQRT_PI * diff * (x * x).exp()
        } else if x <= 25.0 {
            -0.5 * SQRT_PI * (erfcx_cf(x) - two_p * (x * x).exp())
        } else {
            let half_exp = (0.5 * x * x).exp();
            -0.5 * SQRT_PI * (erfcx_cf(x) - (two_p * half_exp) * half_exp)
        };

        let denom = 1.0 + x * u;
        let delta = if denom > 0.25 { -u / denom } else { -u };
        let next = x + delta;
        x = if next > 0.0 { next } else { 0.5 * x };

        if delta.abs() <= 2.0 * f64::EPSILON * x.abs() {
            break;
        }
    }

    x
}

/// Inverse standard normal cumulative distribution function `Φ⁻¹(p)` for `0 < p < 1`.
///
/// Uses a rational initial estimate refined by Halley iterations against pure-Rust
/// `erf` / `erfcx` evaluators, achieving full `f64` accuracy (`< 1e-14`) across `(0, 1)`.
///
/// # Errors
///
/// Returns [`UncertaintyError::InvalidConfidence`] if `p` is not finite or does not satisfy
/// `0.0 < p < 1.0`.
pub fn normal_inv_cdf(p: f64) -> Result<f64, UncertaintyError> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(UncertaintyError::InvalidConfidence);
    }

    if p == 0.5 {
        return Ok(0.0);
    }

    if (0.25..=0.75).contains(&p) {
        let q = 2.0 * (p - 0.5);
        let x = solve_erf_positive(q.abs());

        return Ok(q.signum() * SQRT_2 * x);
    }

    if p < 0.25 {
        let x = solve_erfc_positive(2.0 * p);

        Ok(-SQRT_2 * x)
    } else {
        let x = solve_erfc_positive(2.0 * (1.0 - p));

        Ok(SQRT_2 * x)
    }
}

/// Precomputed overflow- and cancellation-safe Student-*t* Beta coordinates for `t > 0, dof > 0`.
struct StudentTCoords {
    a: f64,
    x: f64,
    y: f64,
    ay: f64,
}

impl StudentTCoords {
    fn new(t: f64, dof: f64) -> Self {
        let a = 0.5 * dof;
        let s = t / dof.sqrt();

        let (x, y, ay) = if s <= 1.0 {
            let s2 = s * s;
            let inv = 1.0 / (1.0 + s2);
            let x = inv;
            let y = s2 * inv;
            let ay = (0.5 * t * t) * inv;
            (x, y, ay)
        } else {
            let inv_s = 1.0 / s;
            let inv_s2 = inv_s * inv_s;
            let inv = 1.0 / (1.0 + inv_s2);
            let x = inv_s2 * inv;
            let y = inv;
            let ay = a * y;
            (x, y, ay)
        };

        Self { a, x, y, ay }
    }

    /// Compute `ln(x^a * y^(1/2) / (scale * B(a, 1/2)))` where `scale = 1` for `a >= 1`
    /// and `scale = a` for `a < 1`, eliminating cancellation at both large and tiny `a`.
    fn ln_front(&self) -> f64 {
        let a = self.a;
        let x = self.x;
        let y = self.y;

        if a >= 12.0 {
            // a * ln(1 - y) = -a*y + a*(ln(1 - y) + y) = -a*y - a*y * ((ln(1 - y) + y) / (-y)).
            let a_ln_x = if y < 0.05 {
                -self.ay - self.ay * ln1pmx_div_x(-y)
            } else {
                a * x.ln()
            };
            let inv_2a = 0.5 / a;
            let a_ln1p = 0.5 * ln1pmx_div_x(inv_2a);
            let rem_diff = stirling_rem(a) - stirling_rem(a + 0.5);

            return a_ln_x + 0.5 * (self.ay.ln() - LN_PI) + a_ln1p - rem_diff;
        }

        let ln_x = if y < 0.5 { (-y).ln_1p() } else { x.ln() };
        let ln_y = if x < 0.5 { (-x).ln_1p() } else { y.ln() };

        if a >= 1.0 {
            let ln_b = ln_gamma(a) + 0.5 * LN_PI - ln_gamma(a + 0.5);
            a * ln_x + 0.5 * ln_y - ln_b
        } else {
            // scale = a, so a * B(a, 1/2) = Gamma(a + 1) * sqrt(pi) / Gamma(a + 1/2).
            let ln_ab = ln_gamma(a + 1.0) + 0.5 * LN_PI - ln_gamma(a + 0.5);
            a * ln_x + 0.5 * ln_y - ln_ab
        }
    }
}

/// All-positive hypergeometric series for the central probability `P(|T| <= t) = I_y(1/2, a)`.
fn student_t_central_series(coords: &StudentTCoords) -> f64 {
    let front = coords.ln_front().exp();
    if front == 0.0 {
        return 0.0;
    }

    let two_ay = 2.0 * coords.ay;
    let y = coords.y;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;

    for k in 1..=400 {
        let two_k = (2 * k) as f64;
        term *= (two_ay + (two_k - 1.0) * y) / (two_k + 1.0);
        sum += term;

        if term <= f64::EPSILON * sum {
            break;
        }
    }

    let scale_factor = if coords.a >= 1.0 { 2.0 } else { 2.0 * coords.a };

    (scale_factor * front * sum).clamp(0.0, 1.0)
}

/// Cancellation-free even-contracted continued fraction for the two-sided tail
/// `P(|T| >= t) = I_x(a, 1/2)`, reducing smoothly to the Laplace `erfc` CF as `a -> +inf`.
fn student_t_tail_cf(coords: &StudentTCoords) -> f64 {
    let front = coords.ln_front().exp();
    if front == 0.0 {
        return 0.0;
    }

    let a = coords.a;
    let b = 0.5_f64;
    let x = coords.x;
    let y = coords.y;
    let x2 = x * x;
    let s = a.max(1.0);

    let b0 = (s / (a + 1.0)) * ((1.0 - b) + coords.ay + b * y);
    let mut f = b0;
    let mut c = b0;
    let mut d = 0.0_f64;

    for m in 1..=400 {
        let mf = m as f64;
        let two_m = 2.0 * mf;
        let a_plus_2m = a + two_m;

        let first_ratio = if m == 1 {
            s / (a + 1.0)
        } else {
            (s / (a + two_m - 2.0)) * ((a + mf - 1.0) / (a + two_m - 1.0))
        };

        let a_m = mf
            * (b - mf)
            * x2
            * first_ratio
            * (s / (a + two_m - 1.0))
            * ((a + b + mf - 1.0) / a_plus_2m);

        let b_m = (s / a_plus_2m)
            * ((two_m + 1.0 - b) - ((mf + 1.0) * (mf + 1.0 - b)) / (a_plus_2m + 1.0)
                + ((a + mf) / (a_plus_2m + 1.0)) * (coords.ay + (b + mf) * y)
                + (mf * (b - mf) / (a_plus_2m - 1.0)) * x);

        d = b_m + a_m * d;
        if d.abs() < LENTZ_TINY {
            d = LENTZ_TINY;
        }

        c = b_m + a_m / c;
        if c.abs() < LENTZ_TINY {
            c = LENTZ_TINY;
        }

        d = 1.0 / d;
        let delta = c * d;
        f *= delta;

        if (delta - 1.0).abs() <= f64::EPSILON {
            break;
        }
    }

    (front / f).clamp(0.0, 1.0)
}

/// Evaluate `(P(|T| <= t), P(|T| >= t))` accurately across all `t > 0` and `dof > 0`.
fn student_t_central_and_tail(t: f64, dof: f64) -> (f64, f64) {
    let coords = StudentTCoords::new(t, dof);

    if t <= 1.4 && coords.y < 0.6 {
        let central = student_t_central_series(&coords);
        (central, (1.0 - central).max(0.0))
    } else {
        let tail = student_t_tail_cf(&coords);
        ((1.0 - tail).max(0.0), tail)
    }
}

/// Evaluate `2 * f_t(t; dof)` (the derivative of `P(|T| <= t)`) without overflow or cancellation.
fn student_t_two_sided_pdf(t: f64, dof: f64) -> f64 {
    let a = 0.5 * dof;
    let s = t / dof.sqrt();

    let log_kernel = if s <= 1.0 {
        let s2 = s * s;

        if s2 < 0.05 {
            let t2_half = 0.5 * t * t;
            -t2_half - 0.5 * s2 - (t2_half + 0.5 * s2) * ln1pmx_div_x(s2)
        } else {
            -(a + 0.5) * s2.ln_1p()
        }
    } else {
        let inv_s = 1.0 / s;
        -(a + 0.5) * (2.0 * s.ln() + (inv_s * inv_s).ln_1p())
    };

    let log_norm = if a >= 12.0 {
        let inv_2a = 0.5 / a;
        let a_ln1p = 0.5 * ln1pmx_div_x(inv_2a);
        let rem_diff = stirling_rem(a) - stirling_rem(a + 0.5);

        LN_2 - HALF_LN_2PI + a_ln1p - rem_diff
    } else if a >= 1.0 {
        let ln_b = ln_gamma(a) + 0.5 * LN_PI - ln_gamma(a + 0.5);
        LN_2 - 0.5 * dof.ln() - ln_b
    } else {
        let ln_ab = ln_gamma(a + 1.0) + 0.5 * LN_PI - ln_gamma(a + 0.5);
        LN_2 + 0.5 * (0.5 * a).ln() - ln_ab
    };

    (log_norm + log_kernel).exp()
}

/// Solve for `t > 0` such that:
/// - if `use_central`: `P(|T| <= t) = target` for `target in (0, 0.5]`
/// - otherwise:        `P(|T| >= t) = target` for `target in (0, 0.5]`
fn student_t_quantile_positive(
    use_central: bool,
    target: f64,
    dof: f64,
) -> Result<f64, UncertaintyError> {
    if dof.is_infinite() {
        let x = if use_central {
            solve_erf_positive(target)
        } else {
            solve_erfc_positive(target)
        };

        return Ok(SQRT_2 * x);
    }

    if dof == 1.0 {
        let t = if use_central {
            (0.5 * PI * target).tan()
        } else {
            1.0 / (0.5 * PI * target).tan()
        };

        return t
            .is_finite()
            .then_some(t)
            .ok_or(UncertaintyError::NonFinite);
    }

    if dof == 2.0 {
        let t = if use_central {
            (SQRT_2 * target) / (1.0 - target * target).sqrt()
        } else {
            (SQRT_2 * (1.0 - target)) / (target * (2.0 - target)).sqrt()
        };

        return t
            .is_finite()
            .then_some(t)
            .ok_or(UncertaintyError::NonFinite);
    }

    let z = if use_central {
        SQRT_2 * solve_erf_positive(target)
    } else {
        SQRT_2 * solve_erfc_positive(target)
    };

    let mut t = if dof >= 2.0 {
        let z2 = z * z;
        let g1 = z * (z2 + 1.0) / 4.0;
        let g2 = z * (5.0 * z2 * z2 + 16.0 * z2 + 3.0) / 96.0;
        (z + g1 / dof + g2 / (dof * dof)).max(f64::MIN_POSITIVE)
    } else if use_central {
        let a = 0.5 * dof;
        let ln_ab = ln_gamma(a + 1.0) + 0.5 * LN_PI - ln_gamma(a + 0.5);
        let slope_inv = (0.5 * (0.5 * a).ln() - ln_ab).exp();
        (target / (2.0 * slope_inv)).max(f64::MIN_POSITIVE)
    } else {
        let a = 0.5 * dof;
        let ln_nu_b = LN_2 + ln_gamma(a + 1.0) + 0.5 * LN_PI - ln_gamma(a + 0.5);
        let log_ratio = ((2.0 / target).ln() - ln_nu_b) / dof;
        if log_ratio > 680.0 {
            1.0e150
        } else {
            (dof.sqrt() * log_ratio.exp()).max(z)
        }
    };

    if !t.is_finite() || t <= 0.0 {
        t = z.max(1.0);
    }

    let mut lo = 0.0_f64;
    let mut hi = f64::INFINITY;

    for _ in 0..80 {
        let (central, tail) = student_t_central_and_tail(t, dof);
        let g = if use_central {
            central - target
        } else {
            target - tail
        };

        if g == 0.0 {
            return Ok(t);
        }

        if g < 0.0 {
            lo = lo.max(t);
        } else {
            hi = hi.min(t);
        }

        let pdf2 = student_t_two_sided_pdf(t, dof);
        let mut accepted_halley = false;
        let mut halley_delta = 0.0_f64;

        let t_next = if pdf2 > 0.0 && pdf2.is_finite() {
            let u = g / pdf2;
            let a_plus_half = 0.5 * dof + 0.5;
            let curvature = if t > 1.0e150 {
                a_plus_half / t
            } else {
                a_plus_half * t / (dof + t * t)
            };
            let denom = 1.0 + curvature * u;
            let delta = if denom > 0.25 { -u / denom } else { -u };
            let cand = t + delta;
            let inside = cand > lo && (!hi.is_finite() || cand < hi);

            if inside && cand.is_finite() {
                accepted_halley = true;
                halley_delta = delta;
                cand
            } else if hi.is_finite() {
                if lo > 0.0 && hi / lo > 16.0 {
                    (lo * hi).sqrt()
                } else {
                    lo.midpoint(hi)
                }
            } else if t < 1.0 {
                2.0 * t + 1.0
            } else {
                2.0 * t
            }
        } else if hi.is_finite() {
            if lo > 0.0 && hi / lo > 16.0 {
                (lo * hi).sqrt()
            } else {
                lo.midpoint(hi)
            }
        } else {
            2.0 * t + 1.0
        };

        if !t_next.is_finite() {
            return Err(UncertaintyError::NonFinite);
        }

        let converged_step =
            accepted_halley && halley_delta.abs() <= 4.0 * f64::EPSILON * t_next.abs();
        let converged_bracket = hi.is_finite() && (hi - lo) <= 4.0 * f64::EPSILON * t_next.abs();

        if converged_step || converged_bracket || t_next == t {
            return Ok(t_next);
        }

        t = t_next;
    }

    t.is_finite()
        .then_some(t)
        .ok_or(UncertaintyError::NonFinite)
}

/// Inverse Student-*t* cumulative distribution function `t_{p, ν}` for `0 < p < 1`
/// and positive real degrees of freedom `ν ∈ (0, +∞]`.
///
/// Accepts fractional effective degrees of freedom (such as Welch–Satterthwaite
/// `ν_eff`) and reduces to [`normal_inv_cdf`] when `dof` is `+∞`.
///
/// # Errors
///
/// Returns [`UncertaintyError::InvalidConfidence`] if `p` is not finite or outside `(0, 1)`,
/// [`UncertaintyError::InvalidDegreesOfFreedom`] if `dof` is `NaN` or `<= 0.0`, or
/// [`UncertaintyError::NonFinite`] if the quantile overflows `f64`.
pub fn student_t_inv_cdf(p: f64, dof: f64) -> Result<f64, UncertaintyError> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(UncertaintyError::InvalidConfidence);
    }

    if dof.is_nan() || dof <= 0.0 {
        return Err(UncertaintyError::InvalidDegreesOfFreedom);
    }

    if dof.is_infinite() {
        return normal_inv_cdf(p);
    }

    if p == 0.5 {
        return Ok(0.0);
    }

    let sign = if p > 0.5 { 1.0 } else { -1.0 };
    let t = if (0.25..=0.75).contains(&p) {
        student_t_quantile_positive(true, 2.0 * (p - 0.5).abs(), dof)?
    } else if p < 0.25 {
        student_t_quantile_positive(false, 2.0 * p, dof)?
    } else {
        student_t_quantile_positive(false, 2.0 * (1.0 - p), dof)?
    };

    Ok(sign * t)
}

/// Two-sided GUM coverage factor `k_p = t_{(1 + confidence) / 2, ν}` for confidence
/// level `confidence ∈ (0, 1)` and degrees of freedom `dof ∈ (0, +∞]`.
///
/// For `dof = f64::INFINITY`, returns the standard normal two-sided quantile
/// (for example `k_0.95 ≈ 1.959963984540054`).
///
/// # Errors
///
/// Returns [`UncertaintyError::InvalidConfidence`] if `confidence` is not finite or outside
/// `(0, 1)`, [`UncertaintyError::InvalidDegreesOfFreedom`] if `dof` is `NaN` or `<= 0.0`,
/// or [`UncertaintyError::NonFinite`] if the resulting coverage factor overflows `f64`.
pub fn coverage_factor(confidence: f64, dof: f64) -> Result<f64, UncertaintyError> {
    if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return Err(UncertaintyError::InvalidConfidence);
    }

    if dof.is_nan() || dof <= 0.0 {
        return Err(UncertaintyError::InvalidDegreesOfFreedom);
    }

    if confidence <= 0.5 {
        student_t_quantile_positive(true, confidence, dof)
    } else {
        student_t_quantile_positive(false, 1.0 - confidence, dof)
    }
}
