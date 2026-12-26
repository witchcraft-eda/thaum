use super::{Enclosure, EnclosureError, EnclosureValue, Interval};
use thaum::{Elementary, Magnitude};

/// Registered square roots retain their physical output kind.
pub trait EnclosureRoot: EnclosureValue {
    /// Physical quantity kind produced by taking the square root of `Self`.
    type Root: EnclosureValue<Scalar = Self::Scalar>;
}

impl<Q: EnclosureRoot> Enclosure<Q> {
    /// Strict-domain square root; empty propagates before checking the domain.
    /// Intersect explicitly to clip.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if `self` is nonempty and extends below zero.
    pub fn sqrt(self) -> Result<Enclosure<Q::Root>, EnclosureError> {
        Ok(Enclosure::wrap(self.inner.sqrt()?))
    }
}

impl EnclosureRoot for f32 {
    type Root = Self;
}

impl EnclosureRoot for f64 {
    type Root = Self;
}

impl EnclosureRoot for thaum::Number<f32> {
    type Root = Self;
}

impl EnclosureRoot for thaum::Number<f64> {
    type Root = Self;
}

fn round_f64_to_f32_down(value: f64) -> f32 {
    if value.is_infinite() {
        return value as f32;
    }

    let narrowed = value as f32;

    if narrowed == f32::INFINITY {
        return f32::MAX;
    }

    if f64::from(narrowed) > value {
        narrowed.next_down()
    } else {
        narrowed
    }
}

fn round_f64_to_f32_up(value: f64) -> f32 {
    if value.is_infinite() {
        return value as f32;
    }

    let narrowed = value as f32;

    if narrowed == f32::NEG_INFINITY {
        return f32::MIN;
    }

    if f64::from(narrowed) < value {
        narrowed.next_up()
    } else {
        narrowed
    }
}

fn horner_exp_m1_f64(x: f64) -> Interval<f64> {
    // For |x| <= 0.5 and N = 22:
    //   e^x - 1 = x * P_1(x), where P_k(x) = 1 + (x / (k + 1)) * P_{k + 1}(x)
    //   and |P_22(x) - 1| <= sum_{j >= 1} (0.5 / 23)^j = 1 / 45 < 1 / 32.
    let x_iv = Interval::point(x).expect("finite endpoint");
    let mut acc =
        Interval::from_bounds(1.0 - 0.03125, 1.0 + 0.03125).expect("ordered remainder bounds");

    for k in (2..=22_u32).rev() {
        let denom = Interval::point(f64::from(k)).expect("finite denominator");
        let ratio = x_iv.checked_div(denom).expect("nonzero denominator");
        acc = Interval::ONE + ratio * acc;
    }

    x_iv * acc
}

fn exp_m1_enclosure_f64(x: f64) -> Interval<f64> {
    if x == 0.0 {
        return Interval::ZERO;
    }

    if x >= 710.0 {
        return Interval::from_bounds(f64::MAX, f64::INFINITY).expect("ordered overflow bounds");
    }

    if x <= -54.0 {
        return Interval::from_bounds(-1.0, (-1.0_f64).next_up())
            .expect("ordered negative tail bounds");
    }

    let direct = Interval::point(x).expect("finite endpoint").exp() - Interval::ONE;

    if Magnitude::abs(x) <= 0.5 {
        let taylor = horner_exp_m1_f64(x);
        let combined = direct.intersection(taylor);

        if combined.is_empty() {
            taylor
        } else {
            combined
        }
    } else {
        direct
    }
}

fn exp_m1_point_f64(x: f64, up: bool) -> f64 {
    if x == 0.0 {
        return 0.0;
    }

    if !x.is_finite() {
        return if x.is_sign_negative() {
            -1.0
        } else {
            f64::INFINITY
        };
    }

    let enclosed = exp_m1_enclosure_f64(x);

    if up {
        enclosed.upper().expect("nonempty exp_m1 enclosure")
    } else {
        enclosed.lower().expect("nonempty exp_m1 enclosure")
    }
}

/// Certified enclosure `(lo, hi)` of `sinh(y)` for finite `y >= 0`.
///
/// Uses `sinh(y) = 0.5 * expm1(y) * (1 + exp(-y))` to avoid cancellation near `y = 0`,
/// and enforces the exact inequality `sinh(y) >= y` for `y >= 0`.
fn sinh_nonneg_bounds_f64(y: f64) -> (f64, f64) {
    if y == 0.0 {
        return (0.0, 0.0);
    }

    if y >= 711.0 {
        return (f64::MAX, f64::INFINITY);
    }

    let half = Interval::point(0.5).expect("finite");
    let em1 = exp_m1_enclosure_f64(y);
    let exp_neg = Interval::point(-y).expect("finite").exp();
    let via_expm1 = half * em1 * (Interval::ONE + exp_neg);

    let enclosed = if y > 0.5 {
        let exp_pos = Interval::point(y).expect("finite").exp();
        let direct = half * (exp_pos - exp_neg);
        let combined = via_expm1.intersection(direct);

        if combined.is_empty() {
            direct
        } else {
            combined
        }
    } else {
        via_expm1
    };

    let lo = enclosed.lower().expect("nonempty sinh").max(y);
    let hi = enclosed.upper().expect("nonempty sinh");

    (lo, hi)
}

/// Certified enclosure `(lo, hi)` of `cosh(y)` for finite `y >= 0`.
///
/// Uses `cosh(y) = 1 + 0.5 * expm1(y)^2 * exp(-y)` for `y <= 1` so tiny
/// arguments near `acosh(1 + eps)` retain full precision, and
/// `0.5 * (exp(y) + exp(-y))` for larger arguments.
fn cosh_nonneg_bounds_f64(y: f64) -> (f64, f64) {
    if y == 0.0 {
        return (1.0, 1.0);
    }

    if y >= 711.0 {
        return (f64::MAX, f64::INFINITY);
    }

    let half = Interval::point(0.5).expect("finite");
    let exp_neg = Interval::point(-y).expect("finite").exp();

    let enclosed = if y <= 1.0 {
        let em1 = exp_m1_enclosure_f64(y);
        Interval::ONE + half * em1.square() * exp_neg
    } else {
        let exp_pos = Interval::point(y).expect("finite").exp();
        half * (exp_pos + exp_neg)
    };

    let lo = enclosed.lower().expect("nonempty cosh").max(1.0);
    let hi = enclosed.upper().expect("nonempty cosh");

    (lo, hi)
}

/// Certified enclosure `(lo, hi)` of `tanh(y)` for finite `y >= 0`.
///
/// Uses the monotone formula `u / (u + 2)` with `u = expm1(2y)` for `y < 0.5`
/// (avoiding cancellation near `y = 0`), `1 - 2 / (exp(2y) + 1)` for `0.5 <= y < 30`,
/// and exact asymptotic bounds for `y >= 30`.
fn tanh_nonneg_bounds_f64(y: f64) -> (f64, f64) {
    if y == 0.0 {
        return (0.0, 0.0);
    }

    if y >= 30.0 {
        return ((1.0_f64).next_down(), 1.0);
    }

    let two = Interval::point(2.0).expect("finite");

    if y < 0.5 {
        let two_y = 2.0 * y;
        let u_lo = exp_m1_point_f64(two_y, false);
        let u_hi = exp_m1_point_f64(two_y, true);

        let lo_iv = Interval::point(u_lo).expect("finite");
        let hi_iv = Interval::point(u_hi).expect("finite");

        let lo = lo_iv
            .checked_div(lo_iv + two)
            .expect("u_lo + 2 >= 2")
            .lower()
            .expect("nonempty tanh lower");
        let hi = hi_iv
            .checked_div(hi_iv + two)
            .expect("u_hi + 2 >= 2")
            .upper()
            .expect("nonempty tanh upper")
            .min(y)
            .min(1.0);

        return (lo, hi);
    }

    let exp_2y = Interval::point(2.0 * y).expect("finite").exp();
    let frac = two
        .checked_div(exp_2y + Interval::ONE)
        .expect("exp(2y) + 1 > 1");
    let enclosed = Interval::ONE - frac;

    let lo = enclosed.lower().expect("nonempty tanh lower").max(0.0);
    let hi = enclosed.upper().expect("nonempty tanh upper").min(1.0);

    (lo, hi)
}

fn ln_1p_point_f64(x: f64, up: bool) -> f64 {
    const MAX_VERIFY_STEPS: u32 = 64;

    if x == 0.0 {
        return 0.0;
    }

    if !x.is_finite() {
        return f64::INFINITY;
    }

    // For very large x, avoid 1 + x overflowing to +inf:
    // ln(x) < ln(1 + x) = ln(x) + ln(1 + 1 / x) < ln(x) + 1 / x.
    if x >= 1e300 {
        let x_iv = Interval::point(x).expect("finite endpoint");
        let ln_x = x_iv.ln().expect("positive x");

        if !up {
            return ln_x.lower().expect("nonempty ln");
        }

        let inv_x = Interval::ONE.checked_div(x_iv).expect("positive x");

        return (ln_x + inv_x).upper().expect("nonempty ln upper");
    }

    let direct = (Interval::point(x).expect("finite endpoint") + Interval::ONE)
        .ln()
        .expect("1 + x > 0");
    let direct_bound = if up {
        direct.upper().expect("nonempty ln_1p")
    } else {
        direct.lower().expect("nonempty ln_1p")
    };

    if Magnitude::abs(x) >= 0.5 {
        return direct_bound;
    }

    let mut y = Elementary::ln_1p(x);

    if !y.is_finite() {
        return direct_bound;
    }

    if up {
        let mut steps = 0;

        while y.is_finite() && exp_m1_point_f64(y, false) < x && steps < MAX_VERIFY_STEPS {
            y = y.next_up();
            steps += 1;
        }

        if y.is_finite() && exp_m1_point_f64(y, false) >= x {
            y.min(direct_bound)
        } else {
            direct_bound
        }
    } else {
        let mut steps = 0;

        while y.is_finite() && exp_m1_point_f64(y, true) > x && steps < MAX_VERIFY_STEPS {
            y = y.next_down();
            steps += 1;
        }

        if y.is_finite() && exp_m1_point_f64(y, true) <= x {
            y.max(direct_bound)
        } else {
            direct_bound
        }
    }
}

fn cbrt_point_f64(x: f64, up: bool) -> f64 {
    if x == 0.0 {
        return 0.0;
    }

    if x < 0.0 {
        return -cbrt_point_f64(-x, !up);
    }

    if !x.is_finite() {
        return f64::INFINITY;
    }

    let mut y = Elementary::cbrt(x).max(0.0);

    if up {
        while y.is_finite() {
            let cube_lo = Interval::point(y)
                .expect("finite")
                .powi(3)
                .expect("positive exponent")
                .lower()
                .expect("nonempty cube");

            if cube_lo >= x {
                break;
            }

            y = y.next_up();
        }
    } else {
        while y > 0.0 {
            let cube_hi = Interval::point(y)
                .expect("finite")
                .powi(3)
                .expect("positive exponent")
                .upper()
                .expect("nonempty cube");

            if cube_hi <= x {
                break;
            }

            y = y.next_down();
        }
    }

    y
}

fn asinh_point_f64(x: f64, up: bool) -> f64 {
    // 2^60: above this threshold, ln(2x) < asinh(x) < ln(2x) + 1 / (4 x^2)
    // avoids sinh overflow near f64::MAX while staying tight.
    const LARGE_THRESHOLD: f64 = 1_152_921_504_606_846_976.0;

    if x == 0.0 {
        return 0.0;
    }

    if x < 0.0 {
        return -asinh_point_f64(-x, !up);
    }

    if !x.is_finite() {
        return f64::INFINITY;
    }

    if x >= LARGE_THRESHOLD {
        let x_iv = Interval::point(x).expect("finite");
        let ln_2x = x_iv.ln().expect("positive x")
            + Interval::point(2.0)
                .expect("finite")
                .ln()
                .expect("positive");

        if !up {
            return ln_2x.lower().expect("nonempty ln_2x");
        }

        let corr = Interval::point(0.25)
            .expect("finite")
            .checked_div(x_iv)
            .expect("positive x")
            .checked_div(x_iv)
            .expect("positive x");

        return (ln_2x + corr).upper().expect("nonempty asinh upper");
    }

    let mut y = Elementary::asinh(x).max(0.0);

    if up {
        while y.is_finite() {
            let (sinh_lo, _) = sinh_nonneg_bounds_f64(y);

            if sinh_lo >= x {
                break;
            }

            y = y.next_up();
        }
    } else {
        while y > 0.0 {
            let (_, sinh_hi) = sinh_nonneg_bounds_f64(y);

            if sinh_hi <= x {
                break;
            }

            y = y.next_down();
        }
    }

    y
}

fn acosh_point_f64(x: f64, up: bool) -> f64 {
    // 2^60: above this threshold, ln(2x) - 1 / x^2 < acosh(x) < ln(2x).
    const LARGE_THRESHOLD: f64 = 1_152_921_504_606_846_976.0;

    if x == 1.0 {
        return 0.0;
    }

    if !x.is_finite() {
        return f64::INFINITY;
    }

    if x >= LARGE_THRESHOLD {
        let x_iv = Interval::point(x).expect("finite");
        let ln_2x = x_iv.ln().expect("positive x")
            + Interval::point(2.0)
                .expect("finite")
                .ln()
                .expect("positive");

        if up {
            return ln_2x.upper().expect("nonempty ln_2x");
        }

        let corr = Interval::ONE
            .checked_div(x_iv)
            .expect("positive x")
            .checked_div(x_iv)
            .expect("positive x");

        return (ln_2x - corr)
            .lower()
            .expect("nonempty acosh lower")
            .max(0.0);
    }

    let mut y = Elementary::acosh(x).max(0.0);

    if up {
        while y.is_finite() {
            let (cosh_lo, _) = cosh_nonneg_bounds_f64(y);

            if cosh_lo >= x {
                break;
            }

            y = y.next_up();
        }
    } else {
        while y > 0.0 {
            let (_, cosh_hi) = cosh_nonneg_bounds_f64(y);

            if cosh_hi <= x {
                break;
            }

            y = y.next_down();
        }
    }

    y
}

fn atanh_point_f64(x: f64, up: bool) -> f64 {
    if x == 0.0 {
        return 0.0;
    }

    if x < 0.0 {
        return -atanh_point_f64(-x, !up);
    }

    let mut y = Elementary::atanh(x).max(0.0);

    if up {
        while y.is_finite() {
            let (tanh_lo, _) = tanh_nonneg_bounds_f64(y);

            if tanh_lo >= x {
                break;
            }

            y = y.next_up();
        }
    } else {
        while y > 0.0 {
            let (_, tanh_hi) = tanh_nonneg_bounds_f64(y);

            if tanh_hi <= x {
                break;
            }

            y = y.next_down();
        }
    }

    // For x >= 0.5, 1 - x is exact by Sterbenz's lemma; intersecting with the
    // certified logarithmic formula keeps bounds tight near x -> 1.
    if x >= 0.5 {
        let x_iv = Interval::point(x).expect("finite");
        let ratio = (Interval::ONE + x_iv)
            .checked_div(Interval::ONE - x_iv)
            .expect("1 - x > 0");
        let direct = Interval::point(0.5).expect("finite") * ratio.ln().expect("positive ratio");

        if up {
            y = y.min(direct.upper().expect("nonempty atanh"));
        } else {
            y = y.max(direct.lower().expect("nonempty atanh"));
        }
    }

    y
}

trait CertifiedFunctions: Sized {
    fn exp_m1_certified(self) -> Self;
    fn ln_1p_certified(self) -> Result<Self, EnclosureError>;
    fn cbrt_certified(self) -> Self;
    fn asinh_certified(self) -> Self;
    fn acosh_certified(self) -> Result<Self, EnclosureError>;
    fn atanh_certified(self) -> Result<Self, EnclosureError>;
}

impl CertifiedFunctions for Interval<f64> {
    fn exp_m1_certified(self) -> Self {
        let Some((lo, hi)) = self.bounds() else {
            return Self::empty();
        };

        Self::from_bounds(exp_m1_point_f64(lo, false), exp_m1_point_f64(hi, true))
            .expect("certified ordered exp_m1 bounds")
    }

    fn ln_1p_certified(self) -> Result<Self, EnclosureError> {
        let Some((lo, hi)) = self.bounds() else {
            return Ok(Self::empty());
        };

        if lo <= -1.0 {
            return Err(EnclosureError::OutsideDomain);
        }

        Self::from_bounds(ln_1p_point_f64(lo, false), ln_1p_point_f64(hi, true)).map_err(Into::into)
    }

    fn cbrt_certified(self) -> Self {
        let Some((lo, hi)) = self.bounds() else {
            return Self::empty();
        };

        Self::from_bounds(cbrt_point_f64(lo, false), cbrt_point_f64(hi, true))
            .expect("certified ordered cbrt bounds")
    }

    fn asinh_certified(self) -> Self {
        let Some((lo, hi)) = self.bounds() else {
            return Self::empty();
        };

        Self::from_bounds(asinh_point_f64(lo, false), asinh_point_f64(hi, true))
            .expect("certified ordered asinh bounds")
    }

    fn acosh_certified(self) -> Result<Self, EnclosureError> {
        let Some((lo, hi)) = self.bounds() else {
            return Ok(Self::empty());
        };

        if lo < 1.0 {
            return Err(EnclosureError::OutsideDomain);
        }

        Self::from_bounds(acosh_point_f64(lo, false), acosh_point_f64(hi, true)).map_err(Into::into)
    }

    fn atanh_certified(self) -> Result<Self, EnclosureError> {
        let Some((lo, hi)) = self.bounds() else {
            return Ok(Self::empty());
        };

        if lo <= -1.0 || hi >= 1.0 {
            return Err(EnclosureError::OutsideDomain);
        }

        Self::from_bounds(atanh_point_f64(lo, false), atanh_point_f64(hi, true)).map_err(Into::into)
    }
}

impl CertifiedFunctions for Interval<f32> {
    fn exp_m1_certified(self) -> Self {
        let Some((lo, hi)) = self.bounds() else {
            return Self::empty();
        };

        let lo_64 = exp_m1_point_f64(f64::from(lo), false);
        let hi_64 = exp_m1_point_f64(f64::from(hi), true);

        Self::from_bounds(round_f64_to_f32_down(lo_64), round_f64_to_f32_up(hi_64))
            .expect("certified ordered f32 exp_m1 bounds")
    }

    fn ln_1p_certified(self) -> Result<Self, EnclosureError> {
        let Some((lo, hi)) = self.bounds() else {
            return Ok(Self::empty());
        };

        if lo <= -1.0 {
            return Err(EnclosureError::OutsideDomain);
        }

        let lo_64 = ln_1p_point_f64(f64::from(lo), false);
        let hi_64 = ln_1p_point_f64(f64::from(hi), true);

        Self::from_bounds(round_f64_to_f32_down(lo_64), round_f64_to_f32_up(hi_64))
            .map_err(Into::into)
    }

    fn cbrt_certified(self) -> Self {
        let Some((lo, hi)) = self.bounds() else {
            return Self::empty();
        };

        let lo_64 = cbrt_point_f64(f64::from(lo), false);
        let hi_64 = cbrt_point_f64(f64::from(hi), true);

        Self::from_bounds(round_f64_to_f32_down(lo_64), round_f64_to_f32_up(hi_64))
            .expect("certified ordered f32 cbrt bounds")
    }

    fn asinh_certified(self) -> Self {
        let Some((lo, hi)) = self.bounds() else {
            return Self::empty();
        };

        let lo_64 = asinh_point_f64(f64::from(lo), false);
        let hi_64 = asinh_point_f64(f64::from(hi), true);

        Self::from_bounds(round_f64_to_f32_down(lo_64), round_f64_to_f32_up(hi_64))
            .expect("certified ordered f32 asinh bounds")
    }

    fn acosh_certified(self) -> Result<Self, EnclosureError> {
        let Some((lo, hi)) = self.bounds() else {
            return Ok(Self::empty());
        };

        if lo < 1.0 {
            return Err(EnclosureError::OutsideDomain);
        }

        let lo_64 = acosh_point_f64(f64::from(lo), false);
        let hi_64 = acosh_point_f64(f64::from(hi), true);

        Self::from_bounds(round_f64_to_f32_down(lo_64), round_f64_to_f32_up(hi_64))
            .map_err(Into::into)
    }

    fn atanh_certified(self) -> Result<Self, EnclosureError> {
        let Some((lo, hi)) = self.bounds() else {
            return Ok(Self::empty());
        };

        if lo <= -1.0 || hi >= 1.0 {
            return Err(EnclosureError::OutsideDomain);
        }

        let lo_64 = atanh_point_f64(f64::from(lo), false);
        let hi_64 = atanh_point_f64(f64::from(hi), true);

        Self::from_bounds(round_f64_to_f32_down(lo_64), round_f64_to_f32_up(hi_64))
            .map_err(Into::into)
    }
}

macro_rules! angles {
    ($f:ident) => {
        impl Enclosure<thaum::$f::Angle> {
            /// Sine of a typed angle enclosure.
            pub fn sin(self) -> Enclosure<thaum::Number<$f>> {
                Enclosure::wrap(self.inner.sin())
            }

            /// Cosine of a typed angle enclosure.
            pub fn cos(self) -> Enclosure<thaum::Number<$f>> {
                Enclosure::wrap(self.inner.cos())
            }

            /// Tangent of a typed angle enclosure.
            ///
            /// # Errors
            ///
            /// Returns [`EnclosureError::OutsideDomain`] if `self` is nonempty and contains a
            /// pole `π/2 + kπ` or is unbounded.
            pub fn tan(self) -> Result<Enclosure<thaum::Number<$f>>, EnclosureError> {
                Ok(Enclosure::wrap(self.inner.tan()?))
            }
        }
    };
}

angles!(f32);
angles!(f64);

macro_rules! dimensionless_functions {
    ($ty:ty, $f:ident) => {
        impl Enclosure<$ty> {
            /// Natural exponential `e^x`.
            pub fn exp(self) -> Self {
                Self::wrap(self.inner.exp())
            }

            /// Certified `e^x - 1`, preserving relative accuracy near zero without cancellation.
            pub fn exp_m1(self) -> Self {
                Self::wrap(self.inner.exp_m1_certified())
            }

            /// Natural logarithm `ln(x)`.
            ///
            /// # Errors
            ///
            /// Returns [`EnclosureError::OutsideDomain`] if `self` is nonempty and contains
            /// any value `<= 0`.
            pub fn ln(self) -> Result<Self, EnclosureError> {
                Ok(Self::wrap(self.inner.ln()?))
            }

            /// Certified `ln(1 + x)`, preserving relative accuracy near zero without cancellation.
            ///
            /// # Errors
            ///
            /// Returns [`EnclosureError::OutsideDomain`] if `self` is nonempty and contains
            /// any value `<= -1`.
            pub fn ln_1p(self) -> Result<Self, EnclosureError> {
                Ok(Self::wrap(self.inner.ln_1p_certified()?))
            }

            /// Certified real cube root `x^(1/3)` across negative, zero, and positive enclosures.
            pub fn cbrt(self) -> Self {
                Self::wrap(self.inner.cbrt_certified())
            }

            /// Sine of a dimensionless radian-valued enclosure.
            pub fn sin(self) -> Self {
                Self::wrap(self.inner.sin())
            }

            /// Cosine of a dimensionless radian-valued enclosure.
            pub fn cos(self) -> Self {
                Self::wrap(self.inner.cos())
            }

            /// Tangent of a dimensionless radian-valued enclosure.
            ///
            /// # Errors
            ///
            /// Returns [`EnclosureError::OutsideDomain`] if `self` is nonempty and contains a
            /// pole `π/2 + kπ` or is unbounded.
            pub fn tan(self) -> Result<Self, EnclosureError> {
                Ok(Self::wrap(self.inner.tan()?))
            }

            /// Principal inverse tangent `atan(x)` in radians as the same dimensionless type.
            pub fn atan(self) -> Self {
                Self::wrap(self.inner.atan())
            }

            /// Principal inverse tangent `atan(x)` as a typed [`Angle`](thaum::f64::Angle).
            pub fn atan_angle(self) -> Enclosure<thaum::$f::Angle> {
                Enclosure::wrap(self.inner.atan())
            }

            /// Certified inverse hyperbolic sine `asinh(x)`.
            pub fn asinh(self) -> Self {
                Self::wrap(self.inner.asinh_certified())
            }

            /// Certified inverse hyperbolic cosine `acosh(x)`.
            ///
            /// # Errors
            ///
            /// Returns [`EnclosureError::OutsideDomain`] if `self` is nonempty and contains
            /// any value `< 1`.
            pub fn acosh(self) -> Result<Self, EnclosureError> {
                Ok(Self::wrap(self.inner.acosh_certified()?))
            }

            /// Certified inverse hyperbolic tangent `atanh(x)`.
            ///
            /// # Errors
            ///
            /// Returns [`EnclosureError::OutsideDomain`] if `self` is nonempty and extends
            /// outside `(-1, 1)`.
            pub fn atanh(self) -> Result<Self, EnclosureError> {
                Ok(Self::wrap(self.inner.atanh_certified()?))
            }

            /// Integer power `self^exp`.
            ///
            /// # Errors
            ///
            /// Returns [`EnclosureError::DivisionByZero`] for negative `exp` when `self` is
            /// nonempty and contains zero.
            pub fn powi(self, exp: i32) -> Result<Self, EnclosureError> {
                Ok(Self::wrap(self.inner.powi(exp)?))
            }
        }
    };
}

dimensionless_functions!(f32, f32);
dimensionless_functions!(f64, f64);
dimensionless_functions!(thaum::Number<f32>, f32);
dimensionless_functions!(thaum::Number<f64>, f64);
dimensionless_functions!(thaum::f32::Ratio, f32);
dimensionless_functions!(thaum::f64::Ratio, f64);
