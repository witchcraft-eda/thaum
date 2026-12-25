//! Fixed-size conversion bounds. Normalized binary64 significands retain a
//! separate exponent so decimal/unit cancellation cannot overflow prematurely.
//! All arithmetic reuses the directed basic kernel; no big-number types occur.
use super::{EnclosureError, EnclosureScalar};
use broomstick_interval::conversion::{Endpoint, Rounding};

fn direction(up: bool) -> Rounding {
    if up { Rounding::Up } else { Rounding::Down }
}
use core::{
    cmp::Ordering,
    fmt::Write,
    ops::{Add, Div, Mul, Sub},
};
use num_rational::Ratio;
use num_traits::{CheckedAdd, CheckedMul, CheckedSub, Zero};
const SIGN: u64 = 1 << 63;
const ONE: u64 = 0x3ff0_0000_0000_0000;
const FRACTION: u64 = (1 << 52) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Wide {
    mantissa: u64,
    exponent: i32,
}
impl Wide {
    const ZERO: Self = Self {
        mantissa: 0,
        exponent: 0,
    };
    fn native<F: EnclosureScalar>(value: Endpoint<F>, extra: i32) -> Self {
        if value.is_zero() {
            return Self::ZERO;
        }
        let (n, power) = value.binary_parts().expect("finite conversion input");
        let top = n.ilog2();
        Self {
            mantissa: ONE
                | (((n as u64) << (52 - top)) & FRACTION)
                | if value.is_sign_negative() { SIGN } else { 0 },
            exponent: power + top as i32 + extra,
        }
    }
    fn encoded(self) -> Endpoint<f64> {
        Endpoint::from_bits(self.mantissa)
    }
    fn integer(n: u128, up: bool) -> Self {
        Self::native(
            Endpoint::<f64>::from_ratio(n, 1, 0, false, direction(up)).expect("unit denominator"),
            0,
        )
    }
    fn negate(self) -> Self {
        if self == Self::ZERO {
            self
        } else {
            Self {
                mantissa: self.mantissa ^ SIGN,
                ..self
            }
        }
    }
    fn rounded<F: EnclosureScalar>(self, up: bool) -> Endpoint<F> {
        let value = if self == Self::ZERO {
            Endpoint::ZERO
        } else {
            let (n, power) = self.encoded().binary_parts().expect("finite mantissa");
            Endpoint::<F>::from_ratio(
                n,
                1,
                power + self.exponent,
                self.mantissa & SIGN != 0,
                direction(up),
            )
            .expect("unit denominator")
        };
        if value.is_zero() {
            if up { Endpoint::ZERO } else { -Endpoint::ZERO }
        } else {
            value
        }
    }
    fn add(self, rhs: Self, up: bool) -> Self {
        if self == Self::ZERO {
            return rhs;
        }
        if rhs == Self::ZERO {
            return self;
        }
        let base = self.exponent.max(rhs.exponent);
        // Gaps >65 are below one significand ulp; only the contribution's sign
        // affects directed rounding. The basic kernel handles this sticky case.
        let align = |x: Self| {
            Endpoint::<f64>::from_bits(x.mantissa - (((base - x.exponent).min(65) as u64) << 52))
        };
        Self::native(
            align(self)
                .add_round(align(rhs), direction(up))
                .expect("finite aligned mantissas"),
            base,
        )
    }
    fn multiply(self, rhs: Self, up: bool) -> Self {
        Self::native(
            self.encoded()
                .mul_round(rhs.encoded(), direction(up))
                .expect("finite mantissas"),
            self.exponent + rhs.exponent,
        )
    }
    fn divide(self, rhs: Self, up: bool) -> Self {
        Self::native(
            self.encoded()
                .div_round(rhs.encoded(), direction(up))
                .expect("finite mantissas and positive conversion scale"),
            self.exponent - rhs.exponent,
        )
    }
}
impl Ord for Wide {
    fn cmp(&self, rhs: &Self) -> Ordering {
        if self == rhs {
            return Ordering::Equal;
        }
        if *self == Self::ZERO || *rhs == Self::ZERO || (self.mantissa ^ rhs.mantissa) & SIGN != 0 {
            return self
                .encoded()
                .partial_cmp(&rhs.encoded())
                .expect("finite mantissas");
        }
        let order = self
            .exponent
            .cmp(&rhs.exponent)
            .then((self.mantissa & !SIGN).cmp(&(rhs.mantissa & !SIGN)));
        if self.mantissa & SIGN != 0 {
            order.reverse()
        } else {
            order
        }
    }
}
impl PartialOrd for Wide {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Bounds {
    pub(super) lo: Wide,
    pub(super) hi: Wide,
}
impl Bounds {
    pub(super) const ZERO: Self = Self {
        lo: Wide::ZERO,
        hi: Wide::ZERO,
    };
    const ONE: Self = Self {
        lo: Wide {
            mantissa: ONE,
            exponent: 0,
        },
        hi: Wide {
            mantissa: ONE,
            exponent: 0,
        },
    };
    pub(super) fn integer(n: u128) -> Self {
        if n == 0 {
            return Self::ZERO;
        }
        if n == 1 {
            return Self::ONE;
        }
        Self {
            lo: Wide::integer(n, false),
            hi: Wide::integer(n, true),
        }
    }
    pub(super) fn ratio(n: u128, d: u128) -> Self {
        assert_ne!(d, 0, "positive conversion denominator");
        if n == d {
            return Self::ONE;
        }
        if d == 1 {
            return Self::integer(n);
        }
        // Round the ratio once via the exact restoring-division kernel, which
        // handles full u128 numerators and denominators without widening.
        let round = |up| {
            Endpoint::<f64>::from_ratio(n, d, 0, false, direction(up))
                .expect("validated nonzero denominator")
        };
        Self::native(round(false), round(true))
    }
    pub(super) fn native<F: EnclosureScalar>(lo: Endpoint<F>, hi: Endpoint<F>) -> Self {
        Self {
            lo: Wide::native(lo, 0),
            hi: Wide::native(hi, 0),
        }
    }
    pub(super) fn pow(self, exponent: i32) -> Self {
        let mut base = self;
        let mut power = exponent.unsigned_abs();
        let mut result = Self::integer(1);
        while power != 0 {
            if power & 1 != 0 {
                result = result * base;
            }
            power >>= 1;
            if power != 0 {
                base = base * base;
            }
        }
        if exponent < 0 {
            Self::integer(1) / result
        } else {
            result
        }
    }
    pub(super) fn decimal_power(exponent: i32) -> Self {
        if let Some(n) = 10u128.checked_pow(exponent.unsigned_abs()) {
            if exponent < 0 {
                Self::integer(1) / Self::integer(n)
            } else {
                Self::integer(n)
            }
        } else {
            Self::integer(10).pow(exponent)
        }
    }
    pub(super) fn pi() -> Self {
        // Adjacent binary64 values enclosing real pi.
        Self::native(
            Endpoint::<f64>::from_bits(0x4009_21fb_5444_2d18),
            Endpoint::<f64>::from_bits(0x4009_21fb_5444_2d19),
        )
    }
    pub(super) fn negate(self) -> Self {
        Self {
            lo: self.hi.negate(),
            hi: self.lo.negate(),
        }
    }
    pub(super) fn rounded<F: EnclosureScalar>(self) -> (Endpoint<F>, Endpoint<F>) {
        (self.lo.rounded(false), self.hi.rounded(true))
    }
    pub(super) fn positive(self) -> bool {
        self.lo > Wide::ZERO
    }
    pub(super) fn supported_scale(self) -> bool {
        // Bound repeated user-defined compositions as well as catalog scales.
        // This leaves ample exponent headroom for subsequent reading transforms,
        // exponent alignment, and final endpoint quantization.
        self.lo.exponent.unsigned_abs() <= 65_536 && self.hi.exponent.unsigned_abs() <= 65_536
    }
    fn corners(self, rhs: Self, divide: bool) -> Self {
        let pairs = [
            (self.lo, rhs.lo),
            (self.lo, rhs.hi),
            (self.hi, rhs.lo),
            (self.hi, rhs.hi),
        ];
        let op = |a: Wide, b: Wide, up| {
            if divide {
                a.divide(b, up)
            } else {
                a.multiply(b, up)
            }
        };
        if self.lo == self.hi && rhs.lo == rhs.hi {
            return Self {
                lo: op(self.lo, rhs.lo, false),
                hi: op(self.hi, rhs.hi, true),
            };
        }
        Self {
            lo: pairs
                .map(|(a, b)| op(a, b, false))
                .into_iter()
                .min()
                .unwrap(),
            hi: pairs
                .map(|(a, b)| op(a, b, true))
                .into_iter()
                .max()
                .unwrap(),
        }
    }
}
impl Add for Bounds {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            lo: self.lo.add(rhs.lo, false),
            hi: self.hi.add(rhs.hi, true),
        }
    }
}
impl Sub for Bounds {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            lo: self.lo.add(rhs.hi.negate(), false),
            hi: self.hi.add(rhs.lo.negate(), true),
        }
    }
}
impl Mul for Bounds {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        if self == Self::ZERO || rhs == Self::ZERO {
            return Self::ZERO;
        }
        if self == Self::ONE {
            return rhs;
        }
        if rhs == Self::ONE {
            return self;
        }
        self.corners(rhs, false)
    }
}
impl Div for Bounds {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        if rhs == Self::ONE {
            return self;
        }
        self.corners(rhs, true)
    }
}

/// Checked, allocation-free exact values for input order and affine cancellation.
/// Oversized arithmetic returns None so callers retain their directed fallback.
#[derive(Clone, Copy)]
pub(super) struct Exact {
    magnitude: Ratio<u128>,
    negative: bool,
}
impl Exact {
    pub(super) fn new(n: u128, d: u128, exponent: i32) -> Option<Self> {
        if d == 0 {
            return None;
        }
        Self {
            magnitude: Ratio::new(n, d),
            negative: false,
        }
        .decimal_power(exponent)
    }
    fn decimal_power(mut self, exponent: i32) -> Option<Self> {
        if !self.magnitude.is_zero() {
            // Cancel factors at each step; no intermediate power of ten needs
            // to fit when the resulting reduced ratio does fit.
            let ten = if exponent < 0 {
                Ratio::new(1, 10)
            } else {
                Ratio::from_integer(10)
            };
            for _ in 0..exponent.unsigned_abs() {
                self.magnitude = self.magnitude.checked_mul(&ten)?;
            }
        }
        Some(self)
    }
    pub(super) fn add(self, rhs: Self) -> Option<Self> {
        if self.negative == rhs.negative {
            Some(Self {
                magnitude: self.magnitude.checked_add(&rhs.magnitude)?,
                negative: self.negative,
            })
        } else {
            let (larger, smaller) = if self.magnitude >= rhs.magnitude {
                (self, rhs)
            } else {
                (rhs, self)
            };
            let magnitude = larger.magnitude.checked_sub(&smaller.magnitude)?;
            Some(Self {
                negative: larger.negative && !magnitude.is_zero(),
                magnitude,
            })
        }
    }
    /// Quantize after exact affine arithmetic. Reuse the directed ratio
    /// converter so arbitrary u128 coefficients never exceed kernel bit limits.
    pub(super) fn bounds(self) -> Bounds {
        let bounds = Bounds::ratio(*self.magnitude.numer(), *self.magnitude.denom());
        if self.negative {
            bounds.negate()
        } else {
            bounds
        }
    }
    pub(super) fn cmp(self, rhs: Self) -> Ordering {
        match (self.negative, rhs.negative) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self.magnitude.cmp(&rhs.magnitude),
            (true, true) => rhs.magnitude.cmp(&self.magnitude),
        }
    }
}

/// Exact decimal ordering uses borrowed digits and an exponent, not a float.
#[derive(Clone, Copy)]
pub(super) struct Decimal<'a> {
    digits: &'a str,
    pub(super) exponent: i32,
    negative: bool,
    zero: bool,
}
impl<'a> Decimal<'a> {
    pub(super) fn new(text: &'a str) -> Result<Self, EnclosureError> {
        if text.len() > 4096 {
            return Err(EnclosureError::InvalidDecimal);
        }
        let (negative, text) = if let Some(t) = text.strip_prefix('-') {
            (true, t)
        } else {
            (false, text.strip_prefix('+').unwrap_or(text))
        };
        let (mantissa, exponent) = match text.split_once(['e', 'E']) {
            Some((m, e)) => (
                m,
                e.parse::<i32>()
                    .map_err(|_| EnclosureError::InvalidDecimal)?,
            ),
            None => (text, 0),
        };
        let fractional = mantissa.split_once('.').map_or(0, |(_, r)| r.len());
        let power = exponent
            .checked_sub(fractional as i32)
            .filter(|p| p.unsigned_abs() <= 4096)
            .ok_or(EnclosureError::InvalidDecimal)?;
        if exponent.unsigned_abs() > 4096 || mantissa.is_empty() {
            return Err(EnclosureError::InvalidDecimal);
        }
        let mut dots = 0;
        let mut count = 0;
        let mut first = None;
        for (i, b) in mantissa.bytes().enumerate() {
            if b == b'.' {
                dots += 1;
            } else if b.is_ascii_digit() {
                count += 1;
                if b != b'0' && first.is_none() {
                    first = Some((i, count));
                }
            } else {
                return Err(EnclosureError::InvalidDecimal);
            }
        }
        if dots > 1 || count == 0 {
            return Err(EnclosureError::InvalidDecimal);
        }
        let Some((first, position)) = first else {
            return Ok(Self {
                digits: "0",
                exponent: 0,
                negative: false,
                zero: true,
            });
        };
        Ok(Self {
            digits: &mantissa[first..],
            exponent: power + (count - position),
            negative,
            zero: false,
        })
    }
    fn digits(self) -> impl Iterator<Item = u8> + 'a {
        self.digits.bytes().filter(|&b| b != b'.')
    }
    pub(super) fn exact(self, n: u128, d: u128, exponent: i32) -> Option<Exact> {
        if d == 0 {
            return None;
        }
        if self.zero {
            return Exact::new(0, 1, 0);
        }
        let digits = self.digits.trim_end_matches(['0', '.']);
        let mut coefficient = 0u128;
        let mut count = 0;
        for digit in digits.bytes().filter(|&b| b != b'.') {
            coefficient = coefficient
                .checked_mul(10)?
                .checked_add(u128::from(digit - b'0'))?;
            count += 1;
        }
        let magnitude = Ratio::from_integer(coefficient).checked_mul(&Ratio::new(n, d))?;
        Exact {
            magnitude,
            negative: self.negative && !magnitude.is_zero(),
        }
        .decimal_power(self.exponent + exponent - count + 1)
    }
    pub(super) fn cmp(self, rhs: Decimal<'_>) -> Ordering {
        if self.zero || rhs.zero {
            return match (self.zero, rhs.zero) {
                (true, true) => Ordering::Equal,
                (true, false) => {
                    if rhs.negative {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    }
                }
                _ => {
                    if self.negative {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    }
                }
            };
        }
        if self.negative != rhs.negative {
            return if self.negative {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        let mut order = self.exponent.cmp(&rhs.exponent);
        if order == Ordering::Equal {
            let mut a = self.digits();
            let mut b = rhs.digits();
            loop {
                match (a.next(), b.next()) {
                    (None, None) => break,
                    (a, b) => {
                        order = a.unwrap_or(b'0').cmp(&b.unwrap_or(b'0'));
                        if order != Ordering::Equal {
                            break;
                        }
                    }
                }
            }
        }
        if self.negative {
            order.reverse()
        } else {
            order
        }
    }
    /// Called inside `broomstick_interval::with_nearest`: reuse standard parsing and exact
    /// fixed-decimal formatting to determine which adjacent bound is needed.
    pub(super) fn bounds(self) -> Result<Bounds, EnclosureError> {
        if self.zero {
            return Ok(Bounds::ZERO);
        }
        let mut input = [0u8; 4098];
        let mut len = 0;
        for (i, b) in self.digits().enumerate() {
            input[len] = b;
            len += 1;
            if i == 0 {
                input[len] = b'.';
                len += 1;
            }
        }
        let text =
            core::str::from_utf8(&input[..len]).map_err(|_| EnclosureError::InvalidDecimal)?;
        let nearest: f64 = text.parse().map_err(|_| EnclosureError::InvalidDecimal)?;
        let bits = nearest.to_bits();
        let mut exact = Buffer {
            bytes: [0; 64],
            len: 0,
        };
        // A normalized binary64 in [1,10] has at most 52 fractional binary
        // bits, hence at most 52 decimal fractional digits. This is exact.
        write!(&mut exact, "{nearest:.52}").map_err(|_| EnclosureError::InvalidDecimal)?;
        let exact = core::str::from_utf8(&exact.bytes[..exact.len])
            .map_err(|_| EnclosureError::InvalidDecimal)?;
        let mut normalized = self;
        normalized.negative = false;
        normalized.exponent = 0;
        let order = normalized.cmp(Decimal::new(exact)?);
        let lo = bits - u64::from(order == Ordering::Less);
        let hi = bits + u64::from(order == Ordering::Greater);
        let bounds = Bounds::native(
            Endpoint::<f64>::from_bits(lo),
            Endpoint::<f64>::from_bits(hi),
        ) * Bounds::decimal_power(self.exponent);
        Ok(if self.negative {
            bounds.negate()
        } else {
            bounds
        })
    }
}
struct Buffer {
    bytes: [u8; 64],
    len: usize,
}
impl core::fmt::Write for Buffer {
    fn write_str(&mut self, text: &str) -> core::fmt::Result {
        let end = self.len + text.len();
        let dst = self.bytes.get_mut(self.len..end).ok_or(core::fmt::Error)?;
        dst.copy_from_slice(text.as_bytes());
        self.len = end;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::borrow::ToOwned;
    use alloc::format;
    use alloc::string::String;
    use alloc::vec::Vec;
    use num_bigint::BigInt;
    use num_rational::BigRational;
    // Independent oracles use exact rational arithmetic and adjacent floats.
    fn decimal(text: &str) -> BigRational {
        let (m, e) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
        let power =
            e.parse::<i32>().unwrap() - m.split_once('.').map_or(0, |(_, r)| r.len() as i32);
        let coefficient: BigInt = m.replace('.', "").parse().unwrap();
        BigRational::from_integer(coefficient) * BigRational::from_integer(10.into()).pow(power)
    }

    macro_rules! check_rounding {
        ($candidate:expr, $exact:expr, $up:expr) => {{
            let value = $candidate.to_float();
            let neighbor = if $up {
                value.next_down()
            } else {
                value.next_up()
            };
            if let Some(result) = BigRational::from_float(value) {
                assert!(if $up {
                    result >= $exact
                } else {
                    result <= $exact
                });
            } else {
                assert!(value.is_infinite() && value.is_sign_positive() == $up);
            }
            if let Some(next) = BigRational::from_float(neighbor) {
                assert!(if $up { next < $exact } else { next > $exact });
            }
        }};
    }

    #[test]
    fn pi_scale_encloses_the_decimal_prefix_and_its_successor() {
        let bounds = Bounds::pi();
        assert!(rational(bounds.lo) <= decimal("3.14159265358979323846264338327950288"));
        assert!(rational(bounds.hi) >= decimal("3.14159265358979323846264338327950289"));
    }

    fn rational(value: Wide) -> BigRational {
        let result = BigRational::from_float(value.encoded().to_float()).unwrap();
        if value.exponent >= 0 {
            result * BigInt::from(2).pow(value.exponent as u32)
        } else {
            result / BigInt::from(2).pow(value.exponent.unsigned_abs())
        }
    }
    #[test]
    fn ratio_rounding_near_the_u128_shift_limit() {
        let limit = u128::MAX >> f64::MANTISSA_DIGITS;
        for d in [3, limit, limit + 1, u128::MAX] {
            for n in [1, d - 1, u128::MAX] {
                let expected = BigRational::new(n.into(), d.into());
                let (lo, hi) = Bounds::ratio(n, d).rounded::<f64>();
                assert!(
                    BigRational::from_float(lo.to_float()).unwrap() <= expected
                        && BigRational::from_float(hi.to_float()).unwrap() >= expected
                );
                check_rounding!(lo, expected, false);
                check_rounding!(hi, expected, true);
            }
        }
    }

    #[test]
    fn checked_exact_values_match_big_rational_oracle() {
        let as_big = |value: Exact| {
            let magnitude = BigRational::new(
                BigInt::from(*value.magnitude.numer()),
                BigInt::from(*value.magnitude.denom()),
            );
            if value.negative {
                -magnitude
            } else {
                magnitude
            }
        };
        for text in [
            "0", "-0", "1", "-1", "-273.15", "2.54", "100.00", "1e-38", "1e38",
        ] {
            for (n, d) in [(1, 1), (254, 1), (1, 100), (u128::MAX, u128::MAX - 1)] {
                for exponent in [-3, 0, 3] {
                    let expected = decimal(text)
                        * BigRational::new(BigInt::from(n), BigInt::from(d))
                        * decimal(&format!("1e{exponent}"));
                    let Some(value) = Decimal::new(text).unwrap().exact(n, d, exponent) else {
                        continue;
                    };
                    assert_eq!(as_big(value), expected);
                    let bounds = value.bounds();
                    assert!(rational(bounds.lo) <= expected && rational(bounds.hi) >= expected);
                    let offset = Exact::new(27315, 1, -2).unwrap();
                    if let Some(sum) = value.add(offset) {
                        let expected_sum = &expected + as_big(offset);
                        assert_eq!(as_big(sum), expected_sum);
                        let bounds = sum.bounds();
                        assert!(
                            rational(bounds.lo) <= expected_sum
                                && rational(bounds.hi) >= expected_sum
                        );
                        assert_eq!(value.cmp(offset), expected.cmp(&as_big(offset)));
                    }
                }
            }
        }
        assert!(Exact::new(1, 0, 0).is_none());
        assert!(Exact::new(u128::MAX, 1, 1).is_none());
        assert!(Decimal::new("1").unwrap().exact(1, 0, 0).is_none());
    }
    #[test]
    fn wide_operations_enclose_exact_rationals_and_quantize_both_precisions() {
        let mut seed = 0x1305_9876_1234_abcd_u64;
        for i in 0..192 {
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let a = Wide {
                mantissa: ONE | (next() & (FRACTION | SIGN)),
                exponent: if i == 0 {
                    14000
                } else {
                    (next() % 4097) as i32 - 2048
                },
            };
            let b = Wide {
                mantissa: ONE | (next() & (FRACTION | SIGN)),
                exponent: if i == 0 {
                    -14000
                } else {
                    (next() % 4097) as i32 - 2048
                },
            };
            let ar = rational(a);
            let br = rational(b);
            for (lo, hi, exact) in [
                (a.add(b, false), a.add(b, true), &ar + &br),
                (a.multiply(b, false), a.multiply(b, true), &ar * &br),
                (a.divide(b, false), a.divide(b, true), &ar / &br),
            ] {
                assert!(
                    rational(lo) <= exact && rational(hi) >= exact,
                    "wide enclosure {lo:?} {hi:?}"
                );
            }
            for up in [false, true] {
                check_rounding!(a.rounded::<f32>(up), ar, up);
                check_rounding!(a.rounded::<f64>(up), ar, up);
            }
        }
    }
    #[test]
    fn reused_decimal_converter_contains_exact_input_at_extreme_exponents() {
        let mut cases: Vec<String> = [
            "0",
            "-0",
            "1",
            "-1",
            "0.1",
            "-0.1",
            "9.9999999999999999999999999999999999999999",
            "1.0000000000000000000000000000000000000000000000000001",
            "1e4096",
            "1e-4096",
            "-1e-4096",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        cases.push(format!("1.{}1", "0".repeat(4000)));
        cases.push("9".repeat(4096));
        for exponent in [
            -4000, -1000, -325, -308, -149, -38, -1, 0, 1, 38, 308, 325, 1000, 4000,
        ] {
            for n in [1u128, 3, 9, 1234567890123456789, u128::MAX] {
                cases.push(format!("{n}e{exponent}"));
            }
        }
        for text in cases {
            let exact = decimal(&text);
            let bounds = broomstick_interval::with_nearest(&text, &text, |text, _| {
                Decimal::new(text).unwrap().bounds().unwrap()
            });
            assert!(
                rational(bounds.lo) <= exact && rational(bounds.hi) >= exact,
                "decimal {text}"
            );
        }
    }
    #[test]
    fn decimal_ordering_uses_all_digits_and_preserves_resource_limits() {
        let a = Decimal::new("1.00000000000000000000000000000000000000000000001").unwrap();
        let b = Decimal::new("1.00000000000000000000000000000000000000000000002").unwrap();
        assert!(a.cmp(b).is_lt());
        assert_eq!(
            Decimal::new("1.00")
                .unwrap()
                .cmp(Decimal::new("100e-2").unwrap()),
            Ordering::Equal
        );
        assert_eq!(
            Decimal::new("-0")
                .unwrap()
                .cmp(Decimal::new("+0.00e4000").unwrap()),
            Ordering::Equal
        );
        for bad in [
            "",
            ".",
            "+",
            "1e",
            "1e4097",
            "1e-4097",
            "1.2.3",
            "NaN",
            "inf",
            "1e99999999999",
        ] {
            assert!(Decimal::new(bad).is_err(), "{bad}");
        }
    }
}
