//! Exact arbitrary-precision dyadic oracle tests for adaptive geometric predicates.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use super::exact::{
    incircle2d_exact, incircle2d_exact_slow, insphere3d_exact, insphere3d_exact_slow,
    orient2d_exact, orient3d_det, orient3d_exact, orient3d_exact_slow,
};
use super::expansion::{StackExp, fast_expansion_sum_zeroelim, scale_expansion_zeroelim, two_prod};

/// Independent exact dyadic rational `sign * mag * 2^exp` for ground-truth sign verification.
#[derive(Clone, Debug)]
struct BigDyadic {
    neg: bool,
    limbs: Vec<u32>,
    exp: i32,
}

impl BigDyadic {
    fn zero() -> Self {
        Self {
            neg: false,
            limbs: Vec::new(),
            exp: 0,
        }
    }

    fn from_f64(x: f64) -> Self {
        assert!(x.is_finite());

        if x == 0.0 {
            return Self::zero();
        }

        let bits = x.to_bits();
        let neg = (bits >> 63) != 0;
        let raw_exp = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1_u64 << 52) - 1);

        let (mantissa, exp) = if raw_exp == 0 {
            (frac, 1 - 1023 - 52)
        } else {
            ((1_u64 << 52) | frac, raw_exp - 1023 - 52)
        };

        let mut limbs = Vec::new();
        limbs.push((mantissa & 0xffff_ffff) as u32);
        let hi = (mantissa >> 32) as u32;

        if hi != 0 {
            limbs.push(hi);
        }

        let mut out = Self { neg, limbs, exp };
        out.normalize();
        out
    }

    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }

        if self.limbs.is_empty() {
            self.neg = false;
            self.exp = 0;
        }
    }

    fn signum(&self) -> i8 {
        if self.limbs.is_empty() {
            0
        } else if self.neg {
            -1
        } else {
            1
        }
    }

    fn neg(&self) -> Self {
        let mut out = self.clone();

        if !out.limbs.is_empty() {
            out.neg = !out.neg;
        }

        out
    }

    fn shl_limbs(limbs: &[u32], bits: u32) -> Vec<u32> {
        if limbs.is_empty() || bits == 0 {
            return limbs.to_vec();
        }

        let word_shift = (bits / 32) as usize;
        let bit_shift = bits % 32;
        let mut out = vec![0_u32; word_shift + limbs.len() + 1];

        if bit_shift == 0 {
            out[word_shift..word_shift + limbs.len()].copy_from_slice(limbs);
        } else {
            let mut carry = 0_u64;

            for (i, &w) in limbs.iter().enumerate() {
                let val = ((w as u64) << bit_shift) | carry;
                out[word_shift + i] = (val & 0xffff_ffff) as u32;
                carry = val >> 32;
            }

            out[word_shift + limbs.len()] = carry as u32;
        }

        while out.last() == Some(&0) {
            out.pop();
        }

        out
    }

    fn cmp_mag(a: &[u32], b: &[u32]) -> Ordering {
        a.len().cmp(&b.len()).then_with(|| {
            for (&x, &y) in a.iter().rev().zip(b.iter().rev()) {
                match x.cmp(&y) {
                    Ordering::Equal => continue,
                    non_eq => return non_eq,
                }
            }

            Ordering::Equal
        })
    }

    fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        let n = a.len().max(b.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0_u64;

        for i in 0..n {
            let av = a.get(i).copied().unwrap_or(0) as u64;
            let bv = b.get(i).copied().unwrap_or(0) as u64;
            let sum = av + bv + carry;
            out.push((sum & 0xffff_ffff) as u32);
            carry = sum >> 32;
        }

        if carry != 0 {
            out.push(carry as u32);
        }

        out
    }

    fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(a.len());
        let mut borrow = 0_i64;

        for (i, &a_limb) in a.iter().enumerate() {
            let av = a_limb as i64;
            let bv = b.get(i).copied().unwrap_or(0) as i64;
            let mut diff = av - bv - borrow;

            if diff < 0 {
                diff += 1_i64 << 32;
                borrow = 1;
            } else {
                borrow = 0;
            }

            out.push(diff as u32);
        }

        while out.last() == Some(&0) {
            out.pop();
        }

        out
    }

    fn add(&self, other: &Self) -> Self {
        if self.limbs.is_empty() {
            return other.clone();
        }

        if other.limbs.is_empty() {
            return self.clone();
        }

        let min_exp = self.exp.min(other.exp);
        let a_shift = (self.exp - min_exp) as u32;
        let b_shift = (other.exp - min_exp) as u32;
        let a_limbs = Self::shl_limbs(&self.limbs, a_shift);
        let b_limbs = Self::shl_limbs(&other.limbs, b_shift);

        let mut out = if self.neg == other.neg {
            Self {
                neg: self.neg,
                limbs: Self::add_mag(&a_limbs, &b_limbs),
                exp: min_exp,
            }
        } else {
            match Self::cmp_mag(&a_limbs, &b_limbs) {
                Ordering::Equal => Self::zero(),
                Ordering::Greater => Self {
                    neg: self.neg,
                    limbs: Self::sub_mag(&a_limbs, &b_limbs),
                    exp: min_exp,
                },
                Ordering::Less => Self {
                    neg: other.neg,
                    limbs: Self::sub_mag(&b_limbs, &a_limbs),
                    exp: min_exp,
                },
            }
        };

        out.normalize();
        out
    }

    fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }

    fn mul(&self, other: &Self) -> Self {
        if self.limbs.is_empty() || other.limbs.is_empty() {
            return Self::zero();
        }

        let mut limbs = vec![0_u32; self.limbs.len() + other.limbs.len()];

        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0_u64;

            for (j, &b) in other.limbs.iter().enumerate() {
                let cur = (limbs[i + j] as u64) + (a as u64) * (b as u64) + carry;
                limbs[i + j] = (cur & 0xffff_ffff) as u32;
                carry = cur >> 32;
            }

            limbs[i + other.limbs.len()] = carry as u32;
        }

        let mut out = Self {
            neg: self.neg != other.neg,
            limbs,
            exp: self.exp + other.exp,
        };
        out.normalize();
        out
    }
}

fn f64_sign(v: f64) -> i8 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

fn oracle_orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> i8 {
    let acx = BigDyadic::from_f64(a[0]).sub(&BigDyadic::from_f64(c[0]));
    let acy = BigDyadic::from_f64(a[1]).sub(&BigDyadic::from_f64(c[1]));
    let bcx = BigDyadic::from_f64(b[0]).sub(&BigDyadic::from_f64(c[0]));
    let bcy = BigDyadic::from_f64(b[1]).sub(&BigDyadic::from_f64(c[1]));

    acx.mul(&bcy).sub(&acy.mul(&bcx)).signum()
}

fn oracle_incircle2d(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> i8 {
    let adx = BigDyadic::from_f64(a[0]).sub(&BigDyadic::from_f64(d[0]));
    let ady = BigDyadic::from_f64(a[1]).sub(&BigDyadic::from_f64(d[1]));
    let bdx = BigDyadic::from_f64(b[0]).sub(&BigDyadic::from_f64(d[0]));
    let bdy = BigDyadic::from_f64(b[1]).sub(&BigDyadic::from_f64(d[1]));
    let cdx = BigDyadic::from_f64(c[0]).sub(&BigDyadic::from_f64(d[0]));
    let cdy = BigDyadic::from_f64(c[1]).sub(&BigDyadic::from_f64(d[1]));

    let al = adx.mul(&adx).add(&ady.mul(&ady));
    let bl = bdx.mul(&bdx).add(&bdy.mul(&bdy));
    let cl = cdx.mul(&cdx).add(&cdy.mul(&cdy));

    let bc = bdx.mul(&cdy).sub(&cdx.mul(&bdy));
    let ca = cdx.mul(&ady).sub(&adx.mul(&cdy));
    let ab = adx.mul(&bdy).sub(&bdx.mul(&ady));

    al.mul(&bc).add(&bl.mul(&ca)).add(&cl.mul(&ab)).signum()
}

fn oracle_orient3d(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> i8 {
    let bax = BigDyadic::from_f64(b[0]).sub(&BigDyadic::from_f64(a[0]));
    let bay = BigDyadic::from_f64(b[1]).sub(&BigDyadic::from_f64(a[1]));
    let baz = BigDyadic::from_f64(b[2]).sub(&BigDyadic::from_f64(a[2]));

    let cax = BigDyadic::from_f64(c[0]).sub(&BigDyadic::from_f64(a[0]));
    let cay = BigDyadic::from_f64(c[1]).sub(&BigDyadic::from_f64(a[1]));
    let caz = BigDyadic::from_f64(c[2]).sub(&BigDyadic::from_f64(a[2]));

    let dax = BigDyadic::from_f64(d[0]).sub(&BigDyadic::from_f64(a[0]));
    let day = BigDyadic::from_f64(d[1]).sub(&BigDyadic::from_f64(a[1]));
    let daz = BigDyadic::from_f64(d[2]).sub(&BigDyadic::from_f64(a[2]));

    let m0 = cay.mul(&daz).sub(&caz.mul(&day));
    let m1 = caz.mul(&dax).sub(&cax.mul(&daz));
    let m2 = cax.mul(&day).sub(&cay.mul(&dax));

    bax.mul(&m0).add(&bay.mul(&m1)).add(&baz.mul(&m2)).signum()
}

fn oracle_insphere3d(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], e: [f64; 3]) -> i8 {
    let aex = BigDyadic::from_f64(a[0]).sub(&BigDyadic::from_f64(e[0]));
    let aey = BigDyadic::from_f64(a[1]).sub(&BigDyadic::from_f64(e[1]));
    let aez = BigDyadic::from_f64(a[2]).sub(&BigDyadic::from_f64(e[2]));

    let bex = BigDyadic::from_f64(b[0]).sub(&BigDyadic::from_f64(e[0]));
    let bey = BigDyadic::from_f64(b[1]).sub(&BigDyadic::from_f64(e[1]));
    let bez = BigDyadic::from_f64(b[2]).sub(&BigDyadic::from_f64(e[2]));

    let cex = BigDyadic::from_f64(c[0]).sub(&BigDyadic::from_f64(e[0]));
    let cey = BigDyadic::from_f64(c[1]).sub(&BigDyadic::from_f64(e[1]));
    let cez = BigDyadic::from_f64(c[2]).sub(&BigDyadic::from_f64(e[2]));

    let dex = BigDyadic::from_f64(d[0]).sub(&BigDyadic::from_f64(e[0]));
    let dey = BigDyadic::from_f64(d[1]).sub(&BigDyadic::from_f64(e[1]));
    let dez = BigDyadic::from_f64(d[2]).sub(&BigDyadic::from_f64(e[2]));

    let ab = aex.mul(&bey).sub(&bex.mul(&aey));
    let bc = bex.mul(&cey).sub(&cex.mul(&bey));
    let cd = cex.mul(&dey).sub(&dex.mul(&cey));
    let da = dex.mul(&aey).sub(&aex.mul(&dey));
    let ac = aex.mul(&cey).sub(&cex.mul(&aey));
    let bd = bex.mul(&dey).sub(&dex.mul(&bey));

    let abc = aez.mul(&bc).sub(&bez.mul(&ac)).add(&cez.mul(&ab));
    let bcd = bez.mul(&cd).sub(&cez.mul(&bd)).add(&dez.mul(&bc));
    let cda = cez.mul(&da).add(&dez.mul(&ac)).add(&aez.mul(&cd));
    let dab = dez.mul(&ab).add(&aez.mul(&bd)).add(&bez.mul(&da));

    let al = aex.mul(&aex).add(&aey.mul(&aey)).add(&aez.mul(&aez));
    let bl = bex.mul(&bex).add(&bey.mul(&bey)).add(&bez.mul(&bez));
    let cl = cex.mul(&cex).add(&cey.mul(&cey)).add(&cez.mul(&cez));
    let dl = dex.mul(&dex).add(&dey.mul(&dey)).add(&dez.mul(&dez));

    al.mul(&bcd)
        .sub(&bl.mul(&cda))
        .add(&cl.mul(&dab))
        .sub(&dl.mul(&abc))
        .signum()
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rand_unit(state: &mut u64) -> f64 {
    let bits = splitmix64(state) >> 11;
    (bits as f64) * (1.0 / ((1_u64 << 53) as f64)) * 2.0 - 1.0
}

impl StackExp<1> {
    fn from_single(v: f64) -> Self {
        let mut e = Self::new();

        if v != 0.0 {
            e.push(v);
        }

        e
    }
}

#[test]
fn two_prod_and_stack_expansion_compression_are_exact() {
    let x = 1.0 + f64::EPSILON;
    let (hi, lo) = two_prod(x, x);

    assert_eq!(hi, 1.0 + 2.0 * f64::EPSILON);
    assert_eq!(lo, f64::EPSILON * f64::EPSILON);

    // Multi-scale adversarial sum spanning exponents from 2^-900 to 2^+900.
    let mut exp = StackExp::<64>::new();

    for k in 0..32 {
        let val = f64::from_bits(((1023 - 900 + k * 56) as u64) << 52)
            * if k % 2 == 0 { 1.0 } else { -1.0 };
        let next = StackExp::<1>::from_single(val);
        exp = fast_expansion_sum_zeroelim::<64>(exp.as_slice(), next.as_slice());
    }

    let scaled = scale_expansion_zeroelim::<128>(exp.as_slice(), 1.0 + f64::EPSILON);
    let mut compressed = scaled;
    compressed.compress();

    assert!(compressed.len <= 42);
    assert_eq!(
        f64_sign(scaled.exact_sign_value()),
        f64_sign(compressed.exact_sign_value())
    );
}

#[test]
fn orient2d_and_incircle2d_match_bigint_oracle_on_adversarial_and_cocircular_inputs() {
    let mut rng = 0x1234_5678_9abc_def0_u64;

    // 1. Random + near-collinear + catastrophic-cancellation 2D orientation tests.
    for i in 0..500 {
        let scale = if i % 3 == 0 { 1e12 } else { 1.0 };
        let a = [scale + rand_unit(&mut rng), scale + rand_unit(&mut rng)];
        let b = [scale + rand_unit(&mut rng), scale + rand_unit(&mut rng)];
        let c = if i % 4 == 0 {
            // Nearly collinear point perturbed by a few ULPs.
            let t = 0.5 + rand_unit(&mut rng) * 0.5;
            let pert = (i as f64 - 250.0) * f64::EPSILON * 4.0;
            [
                a[0] + t * (b[0] - a[0]) + pert,
                a[1] + t * (b[1] - a[1]) - pert,
            ]
        } else if i % 4 == 1 {
            // Strictly collinear midpoint.
            [f64::midpoint(a[0], b[0]), f64::midpoint(a[1], b[1])]
        } else {
            [scale + rand_unit(&mut rng), scale + rand_unit(&mut rng)]
        };

        let got = f64_sign(orient2d_exact(a, b, c));
        let expected = oracle_orient2d(a, b, c);

        assert_eq!(
            got, expected,
            "orient2d mismatch at i={i}: {a:?} {b:?} {c:?}"
        );
        assert_eq!(f64_sign(orient2d_exact(a, c, b)), -expected);
    }

    // 2. Random, near-cocircular, and strictly cocircular 2D incircle tests (forcing Stages B/C/D).
    for i in 0..400 {
        let offset = if i % 2 == 0 { 1e8 } else { 0.0 };
        let r = 1.0 + 0.5 * (i % 7) as f64;

        let (a, b, c, d) = if i % 3 == 0 {
            // Strictly cocircular rational Pythagorean points shifted by `offset` (non-zero tails!).
            let pts = [
                [offset + r, offset],
                [offset, offset + r],
                [offset - r, offset],
                [offset + 0.6 * r, offset - 0.8 * r],
            ];
            (pts[0], pts[1], pts[2], pts[3])
        } else if i % 3 == 1 {
            // Near-cocircular perturbation of 1..16 ULPs around a shifted circle.
            let pert = ((i % 9) as f64 - 4.0) * f64::EPSILON * (1.0 + offset);
            (
                [offset + r, offset],
                [offset, offset + r],
                [offset - r, offset],
                [offset, offset - r + pert],
            )
        } else {
            (
                [offset + rand_unit(&mut rng), offset + rand_unit(&mut rng)],
                [offset + rand_unit(&mut rng), offset + rand_unit(&mut rng)],
                [offset + rand_unit(&mut rng), offset + rand_unit(&mut rng)],
                [offset + rand_unit(&mut rng), offset + rand_unit(&mut rng)],
            )
        };

        let got = f64_sign(incircle2d_exact(a, b, c, d));
        let slow = f64_sign(incircle2d_exact_slow(a, b, c, d));
        let expected = oracle_incircle2d(a, b, c, d);

        assert_eq!(got, expected, "incircle2d adaptive mismatch at i={i}");
        assert_eq!(slow, expected, "incircle2d slow mismatch at i={i}");
    }
}

#[test]
fn orient3d_and_insphere3d_match_bigint_oracle_on_coplanar_and_cospherical_inputs() {
    let mut rng = 0xfedc_ba98_7654_3210_u64;

    // 1. Random, near-coplanar, and strictly coplanar 3D orientation tests.
    for i in 0..400 {
        let offset = if i % 2 == 0 { 1e9 } else { 0.0 };
        let a = [
            offset + rand_unit(&mut rng),
            offset + rand_unit(&mut rng),
            offset + rand_unit(&mut rng),
        ];
        let b = [
            offset + rand_unit(&mut rng),
            offset + rand_unit(&mut rng),
            offset + rand_unit(&mut rng),
        ];
        let c = [
            offset + rand_unit(&mut rng),
            offset + rand_unit(&mut rng),
            offset + rand_unit(&mut rng),
        ];
        let d = if i % 4 == 0 {
            // Nearly coplanar point in plane(a, b, c) + tiny perturbation.
            let u = 0.25;
            let v = 0.5;
            let pert = ((i % 7) as f64 - 3.0) * f64::EPSILON * (1.0 + offset * 1e-3);
            [
                a[0] + u * (b[0] - a[0]) + v * (c[0] - a[0]) + pert,
                a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]) - pert,
                a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]) + 0.5 * pert,
            ]
        } else if i % 4 == 1 {
            // Exact affine combination in a shared plane z = offset.
            let ax = [offset + 1.0, offset + 2.0, offset];
            let bx = [offset + 5.0, offset - 1.0, offset];
            let cx = [offset - 3.0, offset + 4.0, offset];
            let dx = [offset + 0.3, offset + 0.7, offset];

            assert_eq!(orient3d_exact(ax, bx, cx, dx), 0.0);
            assert_eq!(orient3d_exact_slow(bx, cx, dx, ax), 0.0);
            continue;
        } else {
            [
                offset + rand_unit(&mut rng),
                offset + rand_unit(&mut rng),
                offset + rand_unit(&mut rng),
            ]
        };

        let got = f64_sign(orient3d_exact(a, b, c, d));
        let slow = f64_sign(orient3d_exact_slow(b, c, d, a));
        let expected = oracle_orient3d(a, b, c, d);

        assert_eq!(got, expected, "orient3d adaptive mismatch at i={i}");
        assert_eq!(slow, expected, "orient3d slow mismatch at i={i}");
        assert_eq!(f64_sign(orient3d_det(b, d, c, a)), -expected);
    }

    // 2. Random, near-cospherical, and strictly cospherical 3D insphere tests (Stages A/B/C/D).
    for i in 0..300 {
        let offset = if i % 2 == 0 { 1e7 } else { 0.0 };
        let r = 1.0 + (i % 5) as f64;

        let (a, b, c, d, e) = if i % 3 == 0 {
            // Strictly cospherical points shifted by non-power-of-two offset so tails != 0
            // and Stage D is guaranteed to execute on cospherical geometry!
            let off = offset + 0.123_456_789;
            (
                [off + r, off, off],
                [off, off + r, off],
                [off, off, off + r],
                [off - r, off, off],
                [off, off - r, off],
            )
        } else if i % 3 == 1 {
            // Near-cospherical perturbation across ULP scales.
            let off = offset + 0.333_333_333_333_333_3;
            let pert = ((i % 11) as f64 - 5.0) * f64::EPSILON * (1.0 + offset);
            (
                [off + r, off, off],
                [off, off + r, off],
                [off, off, off + r],
                [off - r, off, off],
                [off, off, off - r + pert],
            )
        } else {
            (
                [
                    offset + rand_unit(&mut rng),
                    offset + rand_unit(&mut rng),
                    offset + rand_unit(&mut rng),
                ],
                [
                    offset + rand_unit(&mut rng),
                    offset + rand_unit(&mut rng),
                    offset + rand_unit(&mut rng),
                ],
                [
                    offset + rand_unit(&mut rng),
                    offset + rand_unit(&mut rng),
                    offset + rand_unit(&mut rng),
                ],
                [
                    offset + rand_unit(&mut rng),
                    offset + rand_unit(&mut rng),
                    offset + rand_unit(&mut rng),
                ],
                [
                    offset + rand_unit(&mut rng),
                    offset + rand_unit(&mut rng),
                    offset + rand_unit(&mut rng),
                ],
            )
        };

        let got = f64_sign(insphere3d_exact(a, b, c, d, e));
        let slow = f64_sign(insphere3d_exact_slow(a, b, c, d, e));
        let expected = oracle_insphere3d(a, b, c, d, e);

        assert_eq!(got, expected, "insphere3d adaptive mismatch at i={i}");
        assert_eq!(slow, expected, "insphere3d slow mismatch at i={i}");
        assert_eq!(f64_sign(insphere3d_exact(a, b, d, c, e)), -expected);
    }
}
