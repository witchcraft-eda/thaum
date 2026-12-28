//! Stack-resident zero-allocation Shewchuk non-overlapping expansion arithmetic and error bounds.

use thaum::Arithmetic;

// Exact Shewchuk (1997) adaptive floating-point error filter bounds for IEEE-754 double precision
// (unit roundoff epsilon = 2^-53). Stage A filters nearly all non-degenerate queries in a few
// registers; Stages B and C progressively add exact expansion terms before falling back to full
// Stage D exact arithmetic — all with zero heap allocations.
pub(super) const EPSILON: f64 = f64::EPSILON * 0.5;
pub(super) const RESULT_ERR_BOUND: f64 = (3.0 + 8.0 * EPSILON) * EPSILON;

pub(super) const CCW_ERR_BOUND_A: f64 = (3.0 + 16.0 * EPSILON) * EPSILON;
pub(super) const CCW_ERR_BOUND_B: f64 = (2.0 + 12.0 * EPSILON) * EPSILON;
pub(super) const CCW_ERR_BOUND_C: f64 = (9.0 + 64.0 * EPSILON) * EPSILON * EPSILON;

pub(super) const O3D_ERR_BOUND_A: f64 = (7.0 + 56.0 * EPSILON) * EPSILON;
pub(super) const O3D_ERR_BOUND_B: f64 = (3.0 + 28.0 * EPSILON) * EPSILON;
pub(super) const O3D_ERR_BOUND_C: f64 = (26.0 + 288.0 * EPSILON) * EPSILON * EPSILON;

pub(super) const ICC_ERR_BOUND_A: f64 = (10.0 + 96.0 * EPSILON) * EPSILON;
pub(super) const ICC_ERR_BOUND_B: f64 = (4.0 + 48.0 * EPSILON) * EPSILON;
pub(super) const ICC_ERR_BOUND_C: f64 = (44.0 + 576.0 * EPSILON) * EPSILON * EPSILON;

pub(super) const ISP_ERR_BOUND_A: f64 = (16.0 + 224.0 * EPSILON) * EPSILON;
pub(super) const ISP_ERR_BOUND_B: f64 = (5.0 + 72.0 * EPSILON) * EPSILON;
pub(super) const ISP_ERR_BOUND_C: f64 = (71.0 + 1408.0 * EPSILON) * EPSILON * EPSILON;

/// Fixed-capacity stack-resident Shewchuk non-overlapping floating-point expansion.
///
/// Components in `buf[..len]` are strictly non-zero, strongly non-overlapping, and ordered by
/// strictly increasing magnitude (so `buf[len - 1]` carries the exact mathematical sign of the
/// represented real number whenever `len > 0`).
#[derive(Clone, Copy, Debug)]
pub(super) struct StackExp<const CAP: usize> {
    pub(super) len: usize,
    buf: [f64; CAP],
}

impl<const CAP: usize> StackExp<CAP> {
    #[inline]
    pub(super) const fn new() -> Self {
        Self {
            len: 0,
            buf: [0.0; CAP],
        }
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[f64] {
        &self.buf[..self.len]
    }

    #[inline]
    pub(super) fn push(&mut self, value: f64) {
        assert!(
            self.len < CAP,
            "StackExp<{CAP}> capacity overflow at len={}",
            self.len
        );

        self.buf[self.len] = value;
        self.len += 1;
    }

    /// Floating-point approximation of the expansion sum (used by adaptive Stages B and C).
    #[inline]
    pub(super) fn estimate(&self) -> f64 {
        let mut sum = 0.0;

        for &v in &self.buf[..self.len] {
            sum += v;
        }

        sum
    }

    /// Exact-sign most significant non-zero component of a non-overlapping expansion.
    #[inline]
    pub(super) fn exact_sign_value(&self) -> f64 {
        for &v in self.buf[..self.len].iter().rev() {
            if v != 0.0 {
                return v;
            }
        }

        0.0
    }

    /// Shewchuk `Compress` (Theorem 23): in-place linear-time exact compression of a
    /// non-overlapping expansion, reducing any finite IEEE-754 `f64` expansion to at most 42
    /// strongly non-overlapping components while preserving the exact mathematical sum.
    pub(super) fn compress(&mut self) {
        if self.len == 0 {
            return;
        }

        if self.len == 1 {
            if self.buf[0] == 0.0 {
                self.len = 0;
            }

            return;
        }

        let mut bottom = self.len - 1;
        let mut q = self.buf[bottom];

        for i in (0..bottom).rev() {
            let (q_new, hh) = two_sum(q, self.buf[i]);

            if hh != 0.0 {
                self.buf[bottom] = q_new;
                bottom -= 1;
                q = hh;
            } else {
                q = q_new;
            }
        }

        self.buf[bottom] = q;

        let mut top = 0_usize;

        for i in (bottom + 1)..self.len {
            let (q_new, hh) = two_sum(self.buf[i], q);

            if hh != 0.0 {
                self.buf[top] = hh;
                top += 1;
            }

            q = q_new;
        }

        if q != 0.0 {
            self.buf[top] = q;
            top += 1;
        }

        self.len = top;
    }
}

#[inline]
fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let b_virtual = x - a;
    let y = b - b_virtual;

    (x, y)
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let b_virtual = x - a;
    let a_virtual = x - b_virtual;
    let b_roundoff = b - b_virtual;
    let a_roundoff = a - a_virtual;

    (x, a_roundoff + b_roundoff)
}

#[inline]
fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let x = a - b;
    let b_virtual = a - x;
    let a_virtual = x + b_virtual;
    let b_roundoff = b_virtual - b;
    let a_roundoff = a - a_virtual;

    (x, a_roundoff + b_roundoff)
}

#[inline]
pub(super) fn two_diff_tail(a: f64, b: f64, x: f64) -> f64 {
    let b_virtual = a - x;
    let a_virtual = x + b_virtual;
    let b_roundoff = b_virtual - b;
    let a_roundoff = a - a_virtual;

    a_roundoff + b_roundoff
}

#[inline]
pub(super) fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let x = a * b;
    let y = Arithmetic::mul_add(a, b, -x);

    (x, y)
}

#[inline]
fn pair_exp(hi: f64, lo: f64) -> StackExp<2> {
    let mut out = StackExp::<2>::new();

    if lo != 0.0 {
        out.push(lo);
    }

    if hi != 0.0 {
        out.push(hi);
    }

    out
}

#[inline]
pub(super) fn diff_exp(a: f64, b: f64) -> StackExp<2> {
    let (hi, lo) = two_diff(a, b);

    pair_exp(hi, lo)
}

#[inline]
fn prod_exp(a: f64, b: f64) -> StackExp<2> {
    let (hi, lo) = two_prod(a, b);

    pair_exp(hi, lo)
}

/// Shewchuk `Fast-Expansion-Sum` with zero elimination (Theorem 13) in linear `O(m + n)` time.
///
/// Merges two strongly non-overlapping increasing-magnitude expansions `e` and `f` in a single
/// pass. When `NEGATE_F` is `true`, computes `e - f` directly without copying `f`.
#[inline]
fn fast_expansion_sum_zeroelim_impl<const CAP: usize, const NEGATE_F: bool>(
    e: &[f64],
    f: &[f64],
) -> StackExp<CAP> {
    let mut out = StackExp::<CAP>::new();

    if e.is_empty() {
        for &v in f {
            if v != 0.0 {
                out.push(if NEGATE_F { -v } else { v });
            }
        }

        return out;
    }

    if f.is_empty() {
        for &v in e {
            if v != 0.0 {
                out.push(v);
            }
        }

        return out;
    }

    let mut ei = 0_usize;
    let mut fi = 0_usize;
    let mut enow = e[0];
    let mut fnow = if NEGATE_F { -f[0] } else { f[0] };
    let mut q: f64;

    if (fnow > enow) == (fnow > -enow) {
        q = enow;
        ei += 1;

        if ei < e.len() {
            enow = e[ei];
        }
    } else {
        q = fnow;
        fi += 1;

        if fi < f.len() {
            fnow = if NEGATE_F { -f[fi] } else { f[fi] };
        }
    }

    if ei < e.len() && fi < f.len() {
        let (q_new, hh) = if (fnow > enow) == (fnow > -enow) {
            let res = fast_two_sum(enow, q);
            ei += 1;

            if ei < e.len() {
                enow = e[ei];
            }

            res
        } else {
            let res = fast_two_sum(fnow, q);
            fi += 1;

            if fi < f.len() {
                fnow = if NEGATE_F { -f[fi] } else { f[fi] };
            }

            res
        };

        q = q_new;

        if hh != 0.0 {
            out.push(hh);
        }

        while ei < e.len() && fi < f.len() {
            let (q_new, hh) = if (fnow > enow) == (fnow > -enow) {
                let res = two_sum(q, enow);
                ei += 1;

                if ei < e.len() {
                    enow = e[ei];
                }

                res
            } else {
                let res = two_sum(q, fnow);
                fi += 1;

                if fi < f.len() {
                    fnow = if NEGATE_F { -f[fi] } else { f[fi] };
                }

                res
            };

            q = q_new;

            if hh != 0.0 {
                out.push(hh);
            }
        }
    }

    while ei < e.len() {
        let (q_new, hh) = two_sum(q, enow);
        q = q_new;
        ei += 1;

        if ei < e.len() {
            enow = e[ei];
        }

        if hh != 0.0 {
            out.push(hh);
        }
    }

    while fi < f.len() {
        let (q_new, hh) = two_sum(q, fnow);
        q = q_new;
        fi += 1;

        if fi < f.len() {
            fnow = if NEGATE_F { -f[fi] } else { f[fi] };
        }

        if hh != 0.0 {
            out.push(hh);
        }
    }

    if q != 0.0 {
        out.push(q);
    }

    out
}

#[inline]
pub(super) fn fast_expansion_sum_zeroelim<const CAP: usize>(e: &[f64], f: &[f64]) -> StackExp<CAP> {
    fast_expansion_sum_zeroelim_impl::<CAP, false>(e, f)
}

#[inline]
pub(super) fn fast_expansion_diff_zeroelim<const CAP: usize>(
    e: &[f64],
    f: &[f64],
) -> StackExp<CAP> {
    fast_expansion_sum_zeroelim_impl::<CAP, true>(e, f)
}

/// Shewchuk `Scale-Expansion` with zero elimination (Theorem 19) in linear `O(m)` time.
#[inline]
pub(super) fn scale_expansion_zeroelim<const CAP: usize>(e: &[f64], b: f64) -> StackExp<CAP> {
    let mut out = StackExp::<CAP>::new();

    if b == 0.0 || e.is_empty() {
        return out;
    }

    let (mut q, h0) = two_prod(e[0], b);

    if h0 != 0.0 {
        out.push(h0);
    }

    for &en in &e[1..] {
        let (prod_hi, prod_lo) = two_prod(en, b);
        let (sum_q, h1) = two_sum(q, prod_lo);

        if h1 != 0.0 {
            out.push(h1);
        }

        let (new_q, h2) = two_sum(prod_hi, sum_q);
        q = new_q;

        if h2 != 0.0 {
            out.push(h2);
        }
    }

    if q != 0.0 {
        out.push(q);
    }

    out
}

/// Exact product of expansion `e` with a 0..=2 component expansion `p` (`len <= 2`).
#[inline]
pub(super) fn mul_by_pair<const CAP: usize>(e: &[f64], p: &[f64]) -> StackExp<CAP> {
    match p {
        [] => StackExp::new(),
        &[b] => scale_expansion_zeroelim::<CAP>(e, b),
        &[b0, b1] => {
            let s0 = scale_expansion_zeroelim::<CAP>(e, b0);
            let s1 = scale_expansion_zeroelim::<CAP>(e, b1);

            fast_expansion_sum_zeroelim::<CAP>(s0.as_slice(), s1.as_slice())
        }
        _ => unreachable!("mul_by_pair requires a pair expansion of length <= 2"),
    }
}

/// Exact 2x2 determinant `a * d - b * c` where all inputs are scalar `f64`s (length `<= 4`).
#[inline]
pub(super) fn det2_scalar_exp(a: f64, b: f64, c: f64, d: f64) -> StackExp<4> {
    let ad = prod_exp(a, d);
    let bc = prod_exp(b, c);

    fast_expansion_diff_zeroelim::<4>(ad.as_slice(), bc.as_slice())
}

/// Exact 2x2 determinant `a * d - b * c` where all inputs are `<= 2`-component expansions
/// (output length `<= 16`).
#[inline]
pub(super) fn det2_pair_exp(a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> StackExp<16> {
    let ad = mul_by_pair::<8>(a, d);
    let bc = mul_by_pair::<8>(b, c);

    fast_expansion_diff_zeroelim::<16>(ad.as_slice(), bc.as_slice())
}

/// Exact 3x3 cross-minor helper `s1 * m1 +/- s2 * m2 + s3 * m3` with compressed output (`len <= 42`).
#[inline]
pub(super) fn minor3_exact_compressed(
    m1: &[f64],
    s1: &[f64],
    m2: &[f64],
    s2: &[f64],
    sub_second: bool,
    m3: &[f64],
    s3: &[f64],
) -> StackExp<192> {
    let t1 = mul_by_pair::<64>(m1, s1);
    let t2 = mul_by_pair::<64>(m2, s2);
    let t3 = mul_by_pair::<64>(m3, s3);

    let s12 = if sub_second {
        fast_expansion_diff_zeroelim::<128>(t1.as_slice(), t2.as_slice())
    } else {
        fast_expansion_sum_zeroelim::<128>(t1.as_slice(), t2.as_slice())
    };

    let mut total = fast_expansion_sum_zeroelim::<192>(s12.as_slice(), t3.as_slice());
    total.compress();

    total
}

/// Multiply a compressed expansion (`len <= 42`) by `dx^2 + dy^2 + dz^2` (where `dx, dy, dz` are
/// `<= 2`-component exact difference expansions), returning a compressed exact expansion
/// (`len <= 42`).
#[inline]
pub(super) fn lift_term_3d_compressed(
    minor: &[f64],
    dx: &[f64],
    dy: &[f64],
    dz: &[f64],
) -> StackExp<128> {
    let mut mx = mul_by_pair::<256>(minor, dx);
    mx.compress();
    let mut mxx = mul_by_pair::<256>(mx.as_slice(), dx);
    mxx.compress();

    let mut my = mul_by_pair::<256>(minor, dy);
    my.compress();
    let mut myy = mul_by_pair::<256>(my.as_slice(), dy);
    myy.compress();

    let mut mz = mul_by_pair::<256>(minor, dz);
    mz.compress();
    let mut mzz = mul_by_pair::<256>(mz.as_slice(), dz);
    mzz.compress();

    let mut xy = fast_expansion_sum_zeroelim::<128>(mxx.as_slice(), myy.as_slice());
    xy.compress();

    let mut total = fast_expansion_sum_zeroelim::<128>(xy.as_slice(), mzz.as_slice());
    total.compress();

    total
}

/// Stage-B helper for `insphere3d`: multiply a `<= 24`-component minor by `dx^2 + dy^2 + dz^2`
/// where `dx, dy, dz` are scalar `f64`s, returning a compressed exact expansion (`len <= 42`).
#[inline]
pub(super) fn lift_term_3d_scalar_compressed(
    minor: &[f64],
    dx: f64,
    dy: f64,
    dz: f64,
) -> StackExp<288> {
    let mx = scale_expansion_zeroelim::<48>(minor, dx);
    let mxx = scale_expansion_zeroelim::<96>(mx.as_slice(), dx);

    let my = scale_expansion_zeroelim::<48>(minor, dy);
    let myy = scale_expansion_zeroelim::<96>(my.as_slice(), dy);

    let mz = scale_expansion_zeroelim::<48>(minor, dz);
    let mzz = scale_expansion_zeroelim::<96>(mz.as_slice(), dz);

    let xy = fast_expansion_sum_zeroelim::<192>(mxx.as_slice(), myy.as_slice());
    let mut total = fast_expansion_sum_zeroelim::<288>(xy.as_slice(), mzz.as_slice());
    total.compress();

    total
}
