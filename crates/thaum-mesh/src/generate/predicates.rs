//! Exact adaptive floating-point geometric predicates and 2D/3D mesh quality diagnostics.
//!
//! All orientation, in-circle, and in-sphere predicates combine a fast floating-point filter with
//! exact Shewchuk non-overlapping expansion arithmetic (`two_sum`, `two_diff`, `two_prod` via FMA)
//! so every geometric decision in 2D CDT, 3D Bowyer–Watson tetrahedralization, boundary recovery,
//! and sliver exudation has a provably exact sign with `#![forbid(unsafe_code)]`.

use core::cmp::Ordering;

use thaum::f64::{Area, Length, Volume};
use thaum::{Arithmetic, Coordinate, Elementary, Float, Magnitude};

use crate::mesh::{
    CellVertices, Mesh, MeshError, cross3, dot3, norm3, point_si, sub3, tet_signed_volume_si,
    triangle_area_si,
};

const RAD_TO_DEG: f64 = 180.0 / core::f64::consts::PI;

// Exact Shewchuk (1997) adaptive floating-point error filter bounds for IEEE-754 double precision
// (unit roundoff epsilon = 2^-53). Stage A filters nearly all non-degenerate queries in a few
// registers; Stages B and C progressively add exact expansion terms before falling back to full
// Stage D exact arithmetic — all with zero heap allocations.
const EPSILON: f64 = f64::EPSILON * 0.5;
const RESULT_ERR_BOUND: f64 = (3.0 + 8.0 * EPSILON) * EPSILON;

const CCW_ERR_BOUND_A: f64 = (3.0 + 16.0 * EPSILON) * EPSILON;
const CCW_ERR_BOUND_B: f64 = (2.0 + 12.0 * EPSILON) * EPSILON;
const CCW_ERR_BOUND_C: f64 = (9.0 + 64.0 * EPSILON) * EPSILON * EPSILON;

const O3D_ERR_BOUND_A: f64 = (7.0 + 56.0 * EPSILON) * EPSILON;
const O3D_ERR_BOUND_B: f64 = (3.0 + 28.0 * EPSILON) * EPSILON;
const O3D_ERR_BOUND_C: f64 = (26.0 + 288.0 * EPSILON) * EPSILON * EPSILON;

const ICC_ERR_BOUND_A: f64 = (10.0 + 96.0 * EPSILON) * EPSILON;
const ICC_ERR_BOUND_B: f64 = (4.0 + 48.0 * EPSILON) * EPSILON;
const ICC_ERR_BOUND_C: f64 = (44.0 + 576.0 * EPSILON) * EPSILON * EPSILON;

const ISP_ERR_BOUND_A: f64 = (16.0 + 224.0 * EPSILON) * EPSILON;
const ISP_ERR_BOUND_B: f64 = (5.0 + 72.0 * EPSILON) * EPSILON;
const ISP_ERR_BOUND_C: f64 = (71.0 + 1408.0 * EPSILON) * EPSILON * EPSILON;

// ---------------------------------------------------------------------------
// Stack-resident zero-allocation Shewchuk expansion arithmetic (no unsafe, no_std)
// ---------------------------------------------------------------------------

/// Fixed-capacity stack-resident Shewchuk non-overlapping floating-point expansion.
///
/// Components in `buf[..len]` are strictly non-zero, strongly non-overlapping, and ordered by
/// strictly increasing magnitude (so `buf[len - 1]` carries the exact mathematical sign of the
/// represented real number whenever `len > 0`).
#[derive(Clone, Copy, Debug)]
struct StackExp<const CAP: usize> {
    len: usize,
    buf: [f64; CAP],
}

impl<const CAP: usize> StackExp<CAP> {
    #[inline]
    const fn new() -> Self {
        Self {
            len: 0,
            buf: [0.0; CAP],
        }
    }

    #[inline]
    fn as_slice(&self) -> &[f64] {
        &self.buf[..self.len]
    }

    #[inline]
    fn push(&mut self, value: f64) {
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
    fn estimate(&self) -> f64 {
        let mut sum = 0.0;

        for &v in &self.buf[..self.len] {
            sum += v;
        }

        sum
    }

    /// Exact-sign most significant non-zero component of a non-overlapping expansion.
    #[inline]
    fn exact_sign_value(&self) -> f64 {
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
    fn compress(&mut self) {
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
fn two_diff_tail(a: f64, b: f64, x: f64) -> f64 {
    let b_virtual = a - x;
    let a_virtual = x + b_virtual;
    let b_roundoff = b_virtual - b;
    let a_roundoff = a - a_virtual;

    a_roundoff + b_roundoff
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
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
fn diff_exp(a: f64, b: f64) -> StackExp<2> {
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
fn fast_expansion_sum_zeroelim<const CAP: usize>(e: &[f64], f: &[f64]) -> StackExp<CAP> {
    fast_expansion_sum_zeroelim_impl::<CAP, false>(e, f)
}

#[inline]
fn fast_expansion_diff_zeroelim<const CAP: usize>(e: &[f64], f: &[f64]) -> StackExp<CAP> {
    fast_expansion_sum_zeroelim_impl::<CAP, true>(e, f)
}

/// Shewchuk `Scale-Expansion` with zero elimination (Theorem 19) in linear `O(m)` time.
#[inline]
fn scale_expansion_zeroelim<const CAP: usize>(e: &[f64], b: f64) -> StackExp<CAP> {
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
fn mul_by_pair<const CAP: usize>(e: &[f64], p: &[f64]) -> StackExp<CAP> {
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
fn det2_scalar_exp(a: f64, b: f64, c: f64, d: f64) -> StackExp<4> {
    let ad = prod_exp(a, d);
    let bc = prod_exp(b, c);

    fast_expansion_diff_zeroelim::<4>(ad.as_slice(), bc.as_slice())
}

/// Exact 2x2 determinant `a * d - b * c` where all inputs are `<= 2`-component expansions
/// (output length `<= 16`).
#[inline]
fn det2_pair_exp(a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> StackExp<16> {
    let ad = mul_by_pair::<8>(a, d);
    let bc = mul_by_pair::<8>(b, c);

    fast_expansion_diff_zeroelim::<16>(ad.as_slice(), bc.as_slice())
}

/// Exact 3x3 cross-minor helper `s1 * m1 +/- s2 * m2 + s3 * m3` with compressed output (`len <= 42`).
#[inline]
fn minor3_exact_compressed(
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
fn lift_term_3d_compressed(minor: &[f64], dx: &[f64], dy: &[f64], dz: &[f64]) -> StackExp<128> {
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
fn lift_term_3d_scalar_compressed(minor: &[f64], dx: f64, dy: f64, dz: f64) -> StackExp<288> {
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

// ---------------------------------------------------------------------------
// Exact 2D & 3D geometric predicates (adaptive Stages A -> B -> C -> D, 0 heap allocs)
// ---------------------------------------------------------------------------

/// Exact-sign 2D orientation determinant `det([b - a, c - a])`.
///
/// Returns a value whose sign is mathematically exact:
/// - `> 0.0` iff `(a, b, c)` is strictly counter-clockwise (CCW),
/// - `< 0.0` iff `(a, b, c)` is strictly clockwise (CW),
/// - `== 0.0` iff `(a, b, c)` are strictly collinear.
#[inline]
pub fn orient2d_exact(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    let det_left = (a[0] - c[0]) * (b[1] - c[1]);
    let det_right = (a[1] - c[1]) * (b[0] - c[0]);
    let det = det_left - det_right;
    let det_sum = Magnitude::abs(det_left) + Magnitude::abs(det_right);

    if det.is_finite() && det_sum.is_finite() && Magnitude::abs(det) > CCW_ERR_BOUND_A * det_sum {
        return det;
    }

    orient2d_adapt(a, b, c, det_sum)
}

#[cold]
#[inline(never)]
fn orient2d_adapt(a: [f64; 2], b: [f64; 2], c: [f64; 2], det_sum: f64) -> f64 {
    let acx = a[0] - c[0];
    let bcx = b[0] - c[0];
    let acy = a[1] - c[1];
    let bcy = b[1] - c[1];

    // Stage B: exact products of rounded coordinate differences.
    let b_exp = det2_scalar_exp(acx, acy, bcx, bcy);
    let mut det = b_exp.estimate();

    if det.is_finite() && det_sum.is_finite() && Magnitude::abs(det) > CCW_ERR_BOUND_B * det_sum {
        return det;
    }

    // Stage C: first-order tail corrections.
    let acxtail = two_diff_tail(a[0], c[0], acx);
    let bcxtail = two_diff_tail(b[0], c[0], bcx);
    let acytail = two_diff_tail(a[1], c[1], acy);
    let bcytail = two_diff_tail(b[1], c[1], bcy);

    if acxtail == 0.0 && acytail == 0.0 && bcxtail == 0.0 && bcytail == 0.0 {
        return b_exp.exact_sign_value();
    }

    let errbound = CCW_ERR_BOUND_C * det_sum + RESULT_ERR_BOUND * Magnitude::abs(det);
    det += (acx * bcytail + bcy * acxtail) - (acy * bcxtail + bcx * acytail);

    if det.is_finite() && errbound.is_finite() && Magnitude::abs(det) > errbound {
        return det;
    }

    // Stage D: exact zero-alloc expansion (max capacity 16).
    let s1 = det2_scalar_exp(acxtail, acytail, bcx, bcy);
    let c1 = fast_expansion_sum_zeroelim::<8>(b_exp.as_slice(), s1.as_slice());

    let s2 = det2_scalar_exp(acx, acy, bcxtail, bcytail);
    let c2 = fast_expansion_sum_zeroelim::<12>(c1.as_slice(), s2.as_slice());

    let s3 = det2_scalar_exp(acxtail, acytail, bcxtail, bcytail);
    let total = fast_expansion_sum_zeroelim::<16>(c2.as_slice(), s3.as_slice());

    total.exact_sign_value()
}

/// Exact-sign 2D in-circle determinant for counter-clockwise triangle `(a, b, c)` and query `d`.
///
/// When `(a, b, c)` is CCW (`orient2d_exact(a, b, c) > 0`):
/// - `> 0.0` iff `d` lies strictly inside the circumcircle of `(a, b, c)`,
/// - `< 0.0` iff `d` lies strictly outside,
/// - `== 0.0` iff `a, b, c, d` are strictly cocircular.
#[inline]
pub fn incircle2d_exact(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> f64 {
    let adx = a[0] - d[0];
    let bdx = b[0] - d[0];
    let cdx = c[0] - d[0];
    let ady = a[1] - d[1];
    let bdy = b[1] - d[1];
    let cdy = c[1] - d[1];

    let bdxcdy = bdx * cdy;
    let cdxbdy = cdx * bdy;
    let alift = adx * adx + ady * ady;

    let cdxady = cdx * ady;
    let adxcdy = adx * cdy;
    let blift = bdx * bdx + bdy * bdy;

    let adxbdy = adx * bdy;
    let bdxady = bdx * ady;
    let clift = cdx * cdx + cdy * cdy;

    let det = alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) + clift * (adxbdy - bdxady);

    let permanent = (Magnitude::abs(bdxcdy) + Magnitude::abs(cdxbdy)) * alift
        + (Magnitude::abs(cdxady) + Magnitude::abs(adxcdy)) * blift
        + (Magnitude::abs(adxbdy) + Magnitude::abs(bdxady)) * clift;

    if det.is_finite() && permanent.is_finite() && Magnitude::abs(det) > ICC_ERR_BOUND_A * permanent
    {
        return det;
    }

    incircle2d_adapt(a, b, c, d, permanent)
}

#[cold]
#[inline(never)]
fn incircle2d_adapt(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2], permanent: f64) -> f64 {
    let adx = a[0] - d[0];
    let bdx = b[0] - d[0];
    let cdx = c[0] - d[0];
    let ady = a[1] - d[1];
    let bdy = b[1] - d[1];
    let cdy = c[1] - d[1];

    // Stage B: exact expansion on rounded coordinate differences.
    let bc = det2_scalar_exp(bdx, bdy, cdx, cdy);
    let axbc = scale_expansion_zeroelim::<8>(bc.as_slice(), adx);
    let axxbc = scale_expansion_zeroelim::<16>(axbc.as_slice(), adx);
    let aybc = scale_expansion_zeroelim::<8>(bc.as_slice(), ady);
    let ayybc = scale_expansion_zeroelim::<16>(aybc.as_slice(), ady);
    let adet = fast_expansion_sum_zeroelim::<32>(axxbc.as_slice(), ayybc.as_slice());

    let ca = det2_scalar_exp(cdx, cdy, adx, ady);
    let bxca = scale_expansion_zeroelim::<8>(ca.as_slice(), bdx);
    let bxxca = scale_expansion_zeroelim::<16>(bxca.as_slice(), bdx);
    let byca = scale_expansion_zeroelim::<8>(ca.as_slice(), bdy);
    let byyca = scale_expansion_zeroelim::<16>(byca.as_slice(), bdy);
    let bdet = fast_expansion_sum_zeroelim::<32>(bxxca.as_slice(), byyca.as_slice());

    let ab = det2_scalar_exp(adx, ady, bdx, bdy);
    let cxab = scale_expansion_zeroelim::<8>(ab.as_slice(), cdx);
    let cxxab = scale_expansion_zeroelim::<16>(cxab.as_slice(), cdx);
    let cyab = scale_expansion_zeroelim::<8>(ab.as_slice(), cdy);
    let cyyab = scale_expansion_zeroelim::<16>(cyab.as_slice(), cdy);
    let cdet = fast_expansion_sum_zeroelim::<32>(cxxab.as_slice(), cyyab.as_slice());

    let abdet = fast_expansion_sum_zeroelim::<64>(adet.as_slice(), bdet.as_slice());
    let fin1 = fast_expansion_sum_zeroelim::<96>(abdet.as_slice(), cdet.as_slice());

    let mut det = fin1.estimate();

    if det.is_finite() && permanent.is_finite() && Magnitude::abs(det) > ICC_ERR_BOUND_B * permanent
    {
        return det;
    }

    // Stage C: first-order tail corrections.
    let adxtail = two_diff_tail(a[0], d[0], adx);
    let adytail = two_diff_tail(a[1], d[1], ady);
    let bdxtail = two_diff_tail(b[0], d[0], bdx);
    let bdytail = two_diff_tail(b[1], d[1], bdy);
    let cdxtail = two_diff_tail(c[0], d[0], cdx);
    let cdytail = two_diff_tail(c[1], d[1], cdy);

    if adxtail == 0.0
        && adytail == 0.0
        && bdxtail == 0.0
        && bdytail == 0.0
        && cdxtail == 0.0
        && cdytail == 0.0
    {
        return fin1.exact_sign_value();
    }

    let errbound = ICC_ERR_BOUND_C * permanent + RESULT_ERR_BOUND * Magnitude::abs(det);
    det += ((adx * adx + ady * ady)
        * ((bdx * cdytail + cdy * bdxtail) - (bdy * cdxtail + cdx * bdytail))
        + 2.0 * (adx * adxtail + ady * adytail) * (bdx * cdy - bdy * cdx))
        + ((bdx * bdx + bdy * bdy)
            * ((cdx * adytail + ady * cdxtail) - (cdy * adxtail + adx * cdytail))
            + 2.0 * (bdx * bdxtail + bdy * bdytail) * (cdx * ady - cdy * adx))
        + ((cdx * cdx + cdy * cdy)
            * ((adx * bdytail + bdy * adxtail) - (ady * bdxtail + bdx * adytail))
            + 2.0 * (cdx * cdxtail + cdy * cdytail) * (adx * bdy - ady * bdx));

    if det.is_finite() && errbound.is_finite() && Magnitude::abs(det) > errbound {
        return det;
    }

    incircle2d_exact_slow(a, b, c, d)
}

#[cold]
#[inline(never)]
fn incircle2d_exact_slow(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> f64 {
    let adx_e = diff_exp(a[0], d[0]);
    let ady_e = diff_exp(a[1], d[1]);
    let bdx_e = diff_exp(b[0], d[0]);
    let bdy_e = diff_exp(b[1], d[1]);
    let cdx_e = diff_exp(c[0], d[0]);
    let cdy_e = diff_exp(c[1], d[1]);

    let mut bc = det2_pair_exp(
        bdx_e.as_slice(),
        bdy_e.as_slice(),
        cdx_e.as_slice(),
        cdy_e.as_slice(),
    );
    bc.compress();

    let mut ca = det2_pair_exp(
        cdx_e.as_slice(),
        cdy_e.as_slice(),
        adx_e.as_slice(),
        ady_e.as_slice(),
    );
    ca.compress();

    let mut ab = det2_pair_exp(
        adx_e.as_slice(),
        ady_e.as_slice(),
        bdx_e.as_slice(),
        bdy_e.as_slice(),
    );
    ab.compress();

    let lift_2d = |minor: &[f64], dx: &[f64], dy: &[f64]| -> StackExp<128> {
        let mut mx = mul_by_pair::<256>(minor, dx);
        mx.compress();
        let mut mxx = mul_by_pair::<256>(mx.as_slice(), dx);
        mxx.compress();

        let mut my = mul_by_pair::<256>(minor, dy);
        my.compress();
        let mut myy = mul_by_pair::<256>(my.as_slice(), dy);
        myy.compress();

        let mut out = fast_expansion_sum_zeroelim::<128>(mxx.as_slice(), myy.as_slice());
        out.compress();

        out
    };

    let t1 = lift_2d(bc.as_slice(), adx_e.as_slice(), ady_e.as_slice());
    let t2 = lift_2d(ca.as_slice(), bdx_e.as_slice(), bdy_e.as_slice());
    let t3 = lift_2d(ab.as_slice(), cdx_e.as_slice(), cdy_e.as_slice());

    let mut s12 = fast_expansion_sum_zeroelim::<128>(t1.as_slice(), t2.as_slice());
    s12.compress();

    let total = fast_expansion_sum_zeroelim::<128>(s12.as_slice(), t3.as_slice());

    total.exact_sign_value()
}

/// Exact-sign 3D orientation determinant `det([b - a, c - a, d - a]) = 6 * V_signed(a, b, c, d)`.
///
/// Matches [`crate::Mesh`]'s right-handed tetrahedron convention:
/// - `> 0.0` iff `[a, b, c, d]` has strictly positive Jacobian volume,
/// - `< 0.0` iff `[a, b, c, d]` is inverted,
/// - `== 0.0` iff `a, b, c, d` are strictly coplanar.
#[inline]
pub fn orient3d_exact(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    orient3d_det(b, c, d, a)
}

/// Compute exact-sign `det([pa - pd, pb - pd, pc - pd])` (Shewchuk's `orient3d(pa, pb, pc, pd)`).
#[inline]
fn orient3d_det(pa: [f64; 3], pb: [f64; 3], pc: [f64; 3], pd: [f64; 3]) -> f64 {
    let adx = pa[0] - pd[0];
    let bdx = pb[0] - pd[0];
    let cdx = pc[0] - pd[0];

    let ady = pa[1] - pd[1];
    let bdy = pb[1] - pd[1];
    let cdy = pc[1] - pd[1];

    let adz = pa[2] - pd[2];
    let bdz = pb[2] - pd[2];
    let cdz = pc[2] - pd[2];

    let bdxcdy = bdx * cdy;
    let cdxbdy = cdx * bdy;

    let cdxady = cdx * ady;
    let adxcdy = adx * cdy;

    let adxbdy = adx * bdy;
    let bdxady = bdx * ady;

    let det = adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady);

    let permanent = (Magnitude::abs(bdxcdy) + Magnitude::abs(cdxbdy)) * Magnitude::abs(adz)
        + (Magnitude::abs(cdxady) + Magnitude::abs(adxcdy)) * Magnitude::abs(bdz)
        + (Magnitude::abs(adxbdy) + Magnitude::abs(bdxady)) * Magnitude::abs(cdz);

    if det.is_finite() && permanent.is_finite() && Magnitude::abs(det) > O3D_ERR_BOUND_A * permanent
    {
        return det;
    }

    orient3d_adapt(pa, pb, pc, pd, permanent)
}

#[cold]
#[inline(never)]
fn orient3d_adapt(pa: [f64; 3], pb: [f64; 3], pc: [f64; 3], pd: [f64; 3], permanent: f64) -> f64 {
    let adx = pa[0] - pd[0];
    let bdx = pb[0] - pd[0];
    let cdx = pc[0] - pd[0];

    let ady = pa[1] - pd[1];
    let bdy = pb[1] - pd[1];
    let cdy = pc[1] - pd[1];

    let adz = pa[2] - pd[2];
    let bdz = pb[2] - pd[2];
    let cdz = pc[2] - pd[2];

    // Stage B: exact expansion on rounded coordinate differences (max capacity 24).
    let bc = det2_scalar_exp(bdx, bdy, cdx, cdy);
    let ca = det2_scalar_exp(cdx, cdy, adx, ady);
    let ab = det2_scalar_exp(adx, ady, bdx, bdy);

    let adet = scale_expansion_zeroelim::<8>(bc.as_slice(), adz);
    let bdet = scale_expansion_zeroelim::<8>(ca.as_slice(), bdz);
    let cdet = scale_expansion_zeroelim::<8>(ab.as_slice(), cdz);

    let abdet = fast_expansion_sum_zeroelim::<16>(adet.as_slice(), bdet.as_slice());
    let fin1 = fast_expansion_sum_zeroelim::<24>(abdet.as_slice(), cdet.as_slice());

    let mut det = fin1.estimate();

    if det.is_finite() && permanent.is_finite() && Magnitude::abs(det) > O3D_ERR_BOUND_B * permanent
    {
        return det;
    }

    // Stage C: first-order tail corrections.
    let adxtail = two_diff_tail(pa[0], pd[0], adx);
    let bdxtail = two_diff_tail(pb[0], pd[0], bdx);
    let cdxtail = two_diff_tail(pc[0], pd[0], cdx);

    let adytail = two_diff_tail(pa[1], pd[1], ady);
    let bdytail = two_diff_tail(pb[1], pd[1], bdy);
    let cdytail = two_diff_tail(pc[1], pd[1], cdy);

    let adztail = two_diff_tail(pa[2], pd[2], adz);
    let bdztail = two_diff_tail(pb[2], pd[2], bdz);
    let cdztail = two_diff_tail(pc[2], pd[2], cdz);

    if adxtail == 0.0
        && bdxtail == 0.0
        && cdxtail == 0.0
        && adytail == 0.0
        && bdytail == 0.0
        && cdytail == 0.0
        && adztail == 0.0
        && bdztail == 0.0
        && cdztail == 0.0
    {
        return fin1.exact_sign_value();
    }

    let errbound = O3D_ERR_BOUND_C * permanent + RESULT_ERR_BOUND * Magnitude::abs(det);
    det += (adz * ((bdx * cdytail + cdy * bdxtail) - (bdy * cdxtail + cdx * bdytail))
        + adztail * (bdx * cdy - bdy * cdx))
        + (bdz * ((cdx * adytail + ady * cdxtail) - (cdy * adxtail + adx * cdytail))
            + bdztail * (cdx * ady - cdy * adx))
        + (cdz * ((adx * bdytail + bdy * adxtail) - (ady * bdxtail + bdx * adytail))
            + cdztail * (adx * bdy - ady * bdx));

    if det.is_finite() && errbound.is_finite() && Magnitude::abs(det) > errbound {
        return det;
    }

    orient3d_exact_slow(pa, pb, pc, pd)
}

#[cold]
#[inline(never)]
fn orient3d_exact_slow(pa: [f64; 3], pb: [f64; 3], pc: [f64; 3], pd: [f64; 3]) -> f64 {
    let adx_e = diff_exp(pa[0], pd[0]);
    let ady_e = diff_exp(pa[1], pd[1]);
    let adz_e = diff_exp(pa[2], pd[2]);

    let bdx_e = diff_exp(pb[0], pd[0]);
    let bdy_e = diff_exp(pb[1], pd[1]);
    let bdz_e = diff_exp(pb[2], pd[2]);

    let cdx_e = diff_exp(pc[0], pd[0]);
    let cdy_e = diff_exp(pc[1], pd[1]);
    let cdz_e = diff_exp(pc[2], pd[2]);

    let bc_e = det2_pair_exp(
        bdx_e.as_slice(),
        bdy_e.as_slice(),
        cdx_e.as_slice(),
        cdy_e.as_slice(),
    );
    let ca_e = det2_pair_exp(
        cdx_e.as_slice(),
        cdy_e.as_slice(),
        adx_e.as_slice(),
        ady_e.as_slice(),
    );
    let ab_e = det2_pair_exp(
        adx_e.as_slice(),
        ady_e.as_slice(),
        bdx_e.as_slice(),
        bdy_e.as_slice(),
    );

    let t0 = mul_by_pair::<64>(bc_e.as_slice(), adz_e.as_slice());
    let t1 = mul_by_pair::<64>(ca_e.as_slice(), bdz_e.as_slice());
    let t2 = mul_by_pair::<64>(ab_e.as_slice(), cdz_e.as_slice());

    let s01 = fast_expansion_sum_zeroelim::<128>(t0.as_slice(), t1.as_slice());
    let total = fast_expansion_sum_zeroelim::<192>(s01.as_slice(), t2.as_slice());

    total.exact_sign_value()
}

/// Exact-sign 3D orientation determinant `det([b - a, c - a, dir])` where `dir` is an exact
/// direction vector (zero heap allocations).
#[inline]
pub(crate) fn orient3d_vec_exact(a: [f64; 3], b: [f64; 3], c: [f64; 3], dir: [f64; 3]) -> f64 {
    let adx = b[0] - a[0];
    let bdx = c[0] - a[0];
    let cdx = dir[0];

    let ady = b[1] - a[1];
    let bdy = c[1] - a[1];
    let cdy = dir[1];

    let adz = b[2] - a[2];
    let bdz = c[2] - a[2];
    let cdz = dir[2];

    let bdxcdy = bdx * cdy;
    let cdxbdy = cdx * bdy;

    let cdxady = cdx * ady;
    let adxcdy = adx * cdy;

    let adxbdy = adx * bdy;
    let bdxady = bdx * ady;

    let det = adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady);

    let permanent = (Magnitude::abs(bdxcdy) + Magnitude::abs(cdxbdy)) * Magnitude::abs(adz)
        + (Magnitude::abs(cdxady) + Magnitude::abs(adxcdy)) * Magnitude::abs(bdz)
        + (Magnitude::abs(adxbdy) + Magnitude::abs(bdxady)) * Magnitude::abs(cdz);

    if det.is_finite() && permanent.is_finite() && Magnitude::abs(det) > O3D_ERR_BOUND_A * permanent
    {
        return det;
    }

    orient3d_vec_exact_slow(a, b, c, dir)
}

#[cold]
#[inline(never)]
fn orient3d_vec_exact_slow(a: [f64; 3], b: [f64; 3], c: [f64; 3], dir: [f64; 3]) -> f64 {
    let adx_e = diff_exp(b[0], a[0]);
    let ady_e = diff_exp(b[1], a[1]);
    let adz_e = diff_exp(b[2], a[2]);

    let bdx_e = diff_exp(c[0], a[0]);
    let bdy_e = diff_exp(c[1], a[1]);
    let bdz_e = diff_exp(c[2], a[2]);

    let m0_e = det2_pair_exp(
        ady_e.as_slice(),
        adz_e.as_slice(),
        bdy_e.as_slice(),
        bdz_e.as_slice(),
    );
    let m1_e = det2_pair_exp(
        adz_e.as_slice(),
        adx_e.as_slice(),
        bdz_e.as_slice(),
        bdx_e.as_slice(),
    );
    let m2_e = det2_pair_exp(
        adx_e.as_slice(),
        ady_e.as_slice(),
        bdx_e.as_slice(),
        bdy_e.as_slice(),
    );

    let t0 = scale_expansion_zeroelim::<32>(m0_e.as_slice(), dir[0]);
    let t1 = scale_expansion_zeroelim::<32>(m1_e.as_slice(), dir[1]);
    let t2 = scale_expansion_zeroelim::<32>(m2_e.as_slice(), dir[2]);

    let s01 = fast_expansion_sum_zeroelim::<64>(t0.as_slice(), t1.as_slice());
    let total = fast_expansion_sum_zeroelim::<96>(s01.as_slice(), t2.as_slice());

    total.exact_sign_value()
}

/// Exact-sign dot product `(p - a) . dir` (zero heap allocations).
#[inline]
pub(crate) fn dot_diff_exact(p: [f64; 3], a: [f64; 3], dir: [f64; 3]) -> f64 {
    let dx = p[0] - a[0];
    let dy = p[1] - a[1];
    let dz = p[2] - a[2];

    let px = dx * dir[0];
    let py = dy * dir[1];
    let pz = dz * dir[2];

    let sum = px + py + pz;
    let abs_sum = Magnitude::abs(px) + Magnitude::abs(py) + Magnitude::abs(pz);

    if sum.is_finite() && abs_sum.is_finite() && Magnitude::abs(sum) > O3D_ERR_BOUND_A * abs_sum {
        return sum;
    }

    dot_diff_exact_slow(p, a, dir)
}

#[cold]
#[inline(never)]
fn dot_diff_exact_slow(p: [f64; 3], a: [f64; 3], dir: [f64; 3]) -> f64 {
    let dx_e = diff_exp(p[0], a[0]);
    let dy_e = diff_exp(p[1], a[1]);
    let dz_e = diff_exp(p[2], a[2]);

    let t0 = scale_expansion_zeroelim::<4>(dx_e.as_slice(), dir[0]);
    let t1 = scale_expansion_zeroelim::<4>(dy_e.as_slice(), dir[1]);
    let t2 = scale_expansion_zeroelim::<4>(dz_e.as_slice(), dir[2]);

    let s01 = fast_expansion_sum_zeroelim::<8>(t0.as_slice(), t1.as_slice());
    let total = fast_expansion_sum_zeroelim::<12>(s01.as_slice(), t2.as_slice());

    total.exact_sign_value()
}

/// Exact-sign 3D in-sphere determinant for positively oriented tetrahedron `[a, b, c, d]`
/// (`orient3d_exact(a, b, c, d) > 0`) and query point `e`.
///
/// Returns:
/// - `> 0.0` iff `e` lies strictly inside the circumsphere of `[a, b, c, d]`,
/// - `< 0.0` iff `e` lies strictly outside,
/// - `== 0.0` iff `a, b, c, d, e` are strictly cospherical.
#[inline]
pub fn insphere3d_exact(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], e: [f64; 3]) -> f64 {
    let aex = a[0] - e[0];
    let bex = b[0] - e[0];
    let cex = c[0] - e[0];
    let dex = d[0] - e[0];

    let aey = a[1] - e[1];
    let bey = b[1] - e[1];
    let cey = c[1] - e[1];
    let dey = d[1] - e[1];

    let aez = a[2] - e[2];
    let bez = b[2] - e[2];
    let cez = c[2] - e[2];
    let dez = d[2] - e[2];

    let aexbey = aex * bey;
    let bexaey = bex * aey;
    let ab = aexbey - bexaey;

    let bexcey = bex * cey;
    let cexbey = cex * bey;
    let bc = bexcey - cexbey;

    let cexdey = cex * dey;
    let dexcey = dex * cey;
    let cd = cexdey - dexcey;

    let dexaey = dex * aey;
    let aexdey = aex * dey;
    let da = dexaey - aexdey;

    let aexcey = aex * cey;
    let cexaey = cex * aey;
    let ac = aexcey - cexaey;

    let bexdey = bex * dey;
    let dexbey = dex * bey;
    let bd = bexdey - dexbey;

    let abc = aez * bc - bez * ac + cez * ab;
    let bcd = bez * cd - cez * bd + dez * bc;
    let cda = cez * da + dez * ac + aez * cd;
    let dab = dez * ab + aez * bd + bez * da;

    let alift = aex * aex + aey * aey + aez * aez;
    let blift = bex * bex + bey * bey + bez * bez;
    let clift = cex * cex + cey * cey + cez * cez;
    let dlift = dex * dex + dey * dey + dez * dez;

    // For positively oriented [a, b, c, d] (orient3d > 0), -det([a-e, b-e, c-e, d-e; lift]) > 0
    // iff `e` lies strictly inside the circumsphere:
    //   -det = alift * bcd - blift * cda + clift * dab - dlift * abc
    let det = (alift * bcd - blift * cda) + (clift * dab - dlift * abc);

    let aezplus = Magnitude::abs(aez);
    let bezplus = Magnitude::abs(bez);
    let cezplus = Magnitude::abs(cez);
    let dezplus = Magnitude::abs(dez);

    let ab_abs = Magnitude::abs(aexbey) + Magnitude::abs(bexaey);
    let bc_abs = Magnitude::abs(bexcey) + Magnitude::abs(cexbey);
    let cd_abs = Magnitude::abs(cexdey) + Magnitude::abs(dexcey);
    let da_abs = Magnitude::abs(dexaey) + Magnitude::abs(aexdey);
    let ac_abs = Magnitude::abs(aexcey) + Magnitude::abs(cexaey);
    let bd_abs = Magnitude::abs(bexdey) + Magnitude::abs(dexbey);

    let permanent = (cezplus * bd_abs + bezplus * cd_abs + dezplus * bc_abs) * alift
        + (dezplus * ac_abs + cezplus * da_abs + aezplus * cd_abs) * blift
        + (aezplus * bd_abs + dezplus * ab_abs + bezplus * da_abs) * clift
        + (bezplus * ac_abs + aezplus * bc_abs + cezplus * ab_abs) * dlift;

    if det.is_finite() && permanent.is_finite() && Magnitude::abs(det) > ISP_ERR_BOUND_A * permanent
    {
        return det;
    }

    insphere3d_adapt(a, b, c, d, e, permanent)
}

#[cold]
#[inline(never)]
fn insphere3d_adapt(
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    d: [f64; 3],
    e: [f64; 3],
    permanent: f64,
) -> f64 {
    let aex = a[0] - e[0];
    let bex = b[0] - e[0];
    let cex = c[0] - e[0];
    let dex = d[0] - e[0];

    let aey = a[1] - e[1];
    let bey = b[1] - e[1];
    let cey = c[1] - e[1];
    let dey = d[1] - e[1];

    let aez = a[2] - e[2];
    let bez = b[2] - e[2];
    let cez = c[2] - e[2];
    let dez = d[2] - e[2];

    // Stage B: exact expansion on rounded coordinate differences.
    let ab = det2_scalar_exp(aex, aey, bex, bey);
    let bc = det2_scalar_exp(bex, bey, cex, cey);
    let cd = det2_scalar_exp(cex, cey, dex, dey);
    let da = det2_scalar_exp(dex, dey, aex, aey);
    let ac = det2_scalar_exp(aex, aey, cex, cey);
    let bd = det2_scalar_exp(bex, bey, dex, dey);

    let abc = {
        let t1 = scale_expansion_zeroelim::<8>(bc.as_slice(), aez);
        let t2 = scale_expansion_zeroelim::<8>(ac.as_slice(), bez);
        let t3 = scale_expansion_zeroelim::<8>(ab.as_slice(), cez);
        let s12 = fast_expansion_diff_zeroelim::<16>(t1.as_slice(), t2.as_slice());

        fast_expansion_sum_zeroelim::<24>(s12.as_slice(), t3.as_slice())
    };
    let bcd = {
        let t1 = scale_expansion_zeroelim::<8>(cd.as_slice(), bez);
        let t2 = scale_expansion_zeroelim::<8>(bd.as_slice(), cez);
        let t3 = scale_expansion_zeroelim::<8>(bc.as_slice(), dez);
        let s12 = fast_expansion_diff_zeroelim::<16>(t1.as_slice(), t2.as_slice());

        fast_expansion_sum_zeroelim::<24>(s12.as_slice(), t3.as_slice())
    };
    let cda = {
        let t1 = scale_expansion_zeroelim::<8>(da.as_slice(), cez);
        let t2 = scale_expansion_zeroelim::<8>(ac.as_slice(), dez);
        let t3 = scale_expansion_zeroelim::<8>(cd.as_slice(), aez);
        let s12 = fast_expansion_sum_zeroelim::<16>(t1.as_slice(), t2.as_slice());

        fast_expansion_sum_zeroelim::<24>(s12.as_slice(), t3.as_slice())
    };
    let dab = {
        let t1 = scale_expansion_zeroelim::<8>(ab.as_slice(), dez);
        let t2 = scale_expansion_zeroelim::<8>(bd.as_slice(), aez);
        let t3 = scale_expansion_zeroelim::<8>(da.as_slice(), bez);
        let s12 = fast_expansion_sum_zeroelim::<16>(t1.as_slice(), t2.as_slice());

        fast_expansion_sum_zeroelim::<24>(s12.as_slice(), t3.as_slice())
    };

    let adet = lift_term_3d_scalar_compressed(bcd.as_slice(), aex, aey, aez);
    let bdet = lift_term_3d_scalar_compressed(cda.as_slice(), bex, bey, bez);
    let cdet = lift_term_3d_scalar_compressed(dab.as_slice(), cex, cey, cez);
    let ddet = lift_term_3d_scalar_compressed(abc.as_slice(), dex, dey, dez);

    let mut abdet = fast_expansion_diff_zeroelim::<576>(adet.as_slice(), bdet.as_slice());
    abdet.compress();

    let mut cddet = fast_expansion_diff_zeroelim::<576>(cdet.as_slice(), ddet.as_slice());
    cddet.compress();

    let fin1 = fast_expansion_sum_zeroelim::<1152>(abdet.as_slice(), cddet.as_slice());
    let mut det = fin1.estimate();

    if det.is_finite() && permanent.is_finite() && Magnitude::abs(det) > ISP_ERR_BOUND_B * permanent
    {
        return det;
    }

    // Stage C: first-order tail corrections.
    let aextail = two_diff_tail(a[0], e[0], aex);
    let bextail = two_diff_tail(b[0], e[0], bex);
    let cextail = two_diff_tail(c[0], e[0], cex);
    let dextail = two_diff_tail(d[0], e[0], dex);

    let aeytail = two_diff_tail(a[1], e[1], aey);
    let beytail = two_diff_tail(b[1], e[1], bey);
    let ceytail = two_diff_tail(c[1], e[1], cey);
    let deytail = two_diff_tail(d[1], e[1], dey);

    let aeztail = two_diff_tail(a[2], e[2], aez);
    let beztail = two_diff_tail(b[2], e[2], bez);
    let ceztail = two_diff_tail(c[2], e[2], cez);
    let deztail = two_diff_tail(d[2], e[2], dez);

    if aextail == 0.0
        && aeytail == 0.0
        && aeztail == 0.0
        && bextail == 0.0
        && beytail == 0.0
        && beztail == 0.0
        && cextail == 0.0
        && ceytail == 0.0
        && ceztail == 0.0
        && dextail == 0.0
        && deytail == 0.0
        && deztail == 0.0
    {
        return fin1.exact_sign_value();
    }

    let errbound = ISP_ERR_BOUND_C * permanent + RESULT_ERR_BOUND * Magnitude::abs(det);

    let ab_f = aex * bey - bex * aey;
    let bc_f = bex * cey - cex * bey;
    let cd_f = cex * dey - dex * cey;
    let da_f = dex * aey - aex * dey;
    let ac_f = aex * cey - cex * aey;
    let bd_f = bex * dey - dex * bey;

    let d_ab = (aex * beytail + bey * aextail) - (bex * aeytail + aey * bextail);
    let d_bc = (bex * ceytail + cey * bextail) - (cex * beytail + bey * cextail);
    let d_cd = (cex * deytail + dey * cextail) - (dex * ceytail + cey * dextail);
    let d_da = (dex * aeytail + aey * dextail) - (aex * deytail + dey * aextail);
    let d_ac = (aex * ceytail + cey * aextail) - (cex * aeytail + aey * cextail);
    let d_bd = (bex * deytail + dey * bextail) - (dex * beytail + bey * dextail);

    let abc_f = aez * bc_f - bez * ac_f + cez * ab_f;
    let bcd_f = bez * cd_f - cez * bd_f + dez * bc_f;
    let cda_f = cez * da_f + dez * ac_f + aez * cd_f;
    let dab_f = dez * ab_f + aez * bd_f + bez * da_f;

    let d_abc = (aez * d_bc + aeztail * bc_f) - (bez * d_ac + beztail * ac_f)
        + (cez * d_ab + ceztail * ab_f);
    let d_bcd = (bez * d_cd + beztail * cd_f) - (cez * d_bd + ceztail * bd_f)
        + (dez * d_bc + deztail * bc_f);
    let d_cda = (cez * d_da + ceztail * da_f)
        + (dez * d_ac + deztail * ac_f)
        + (aez * d_cd + aeztail * cd_f);
    let d_dab = (dez * d_ab + deztail * ab_f)
        + (aez * d_bd + aeztail * bd_f)
        + (bez * d_da + beztail * da_f);

    let alift = aex * aex + aey * aey + aez * aez;
    let blift = bex * bex + bey * bey + bez * bez;
    let clift = cex * cex + cey * cey + cez * cez;
    let dlift = dex * dex + dey * dey + dez * dez;

    let d_alift = 2.0 * (aex * aextail + aey * aeytail + aez * aeztail);
    let d_blift = 2.0 * (bex * bextail + bey * beytail + bez * beztail);
    let d_clift = 2.0 * (cex * cextail + cey * ceytail + cez * ceztail);
    let d_dlift = 2.0 * (dex * dextail + dey * deytail + dez * deztail);

    det += ((alift * d_bcd + d_alift * bcd_f) - (blift * d_cda + d_blift * cda_f))
        + ((clift * d_dab + d_clift * dab_f) - (dlift * d_abc + d_dlift * abc_f));

    if det.is_finite() && errbound.is_finite() && Magnitude::abs(det) > errbound {
        return det;
    }

    insphere3d_exact_slow(a, b, c, d, e)
}

#[cold]
#[inline(never)]
fn insphere3d_exact_slow(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], e: [f64; 3]) -> f64 {
    let aex_e = diff_exp(a[0], e[0]);
    let aey_e = diff_exp(a[1], e[1]);
    let aez_e = diff_exp(a[2], e[2]);

    let bex_e = diff_exp(b[0], e[0]);
    let bey_e = diff_exp(b[1], e[1]);
    let bez_e = diff_exp(b[2], e[2]);

    let cex_e = diff_exp(c[0], e[0]);
    let cey_e = diff_exp(c[1], e[1]);
    let cez_e = diff_exp(c[2], e[2]);

    let dex_e = diff_exp(d[0], e[0]);
    let dey_e = diff_exp(d[1], e[1]);
    let dez_e = diff_exp(d[2], e[2]);

    let ab_e = det2_pair_exp(
        aex_e.as_slice(),
        aey_e.as_slice(),
        bex_e.as_slice(),
        bey_e.as_slice(),
    );
    let bc_e = det2_pair_exp(
        bex_e.as_slice(),
        bey_e.as_slice(),
        cex_e.as_slice(),
        cey_e.as_slice(),
    );
    let cd_e = det2_pair_exp(
        cex_e.as_slice(),
        cey_e.as_slice(),
        dex_e.as_slice(),
        dey_e.as_slice(),
    );
    let da_e = det2_pair_exp(
        dex_e.as_slice(),
        dey_e.as_slice(),
        aex_e.as_slice(),
        aey_e.as_slice(),
    );
    let ac_e = det2_pair_exp(
        aex_e.as_slice(),
        aey_e.as_slice(),
        cex_e.as_slice(),
        cey_e.as_slice(),
    );
    let bd_e = det2_pair_exp(
        bex_e.as_slice(),
        bey_e.as_slice(),
        dex_e.as_slice(),
        dey_e.as_slice(),
    );

    let abc_e = minor3_exact_compressed(
        bc_e.as_slice(),
        aez_e.as_slice(),
        ac_e.as_slice(),
        bez_e.as_slice(),
        true,
        ab_e.as_slice(),
        cez_e.as_slice(),
    );
    let bcd_e = minor3_exact_compressed(
        cd_e.as_slice(),
        bez_e.as_slice(),
        bd_e.as_slice(),
        cez_e.as_slice(),
        true,
        bc_e.as_slice(),
        dez_e.as_slice(),
    );
    let cda_e = minor3_exact_compressed(
        da_e.as_slice(),
        cez_e.as_slice(),
        ac_e.as_slice(),
        dez_e.as_slice(),
        false,
        cd_e.as_slice(),
        aez_e.as_slice(),
    );
    let dab_e = minor3_exact_compressed(
        ab_e.as_slice(),
        dez_e.as_slice(),
        bd_e.as_slice(),
        aez_e.as_slice(),
        false,
        da_e.as_slice(),
        bez_e.as_slice(),
    );

    let term_a = lift_term_3d_compressed(
        bcd_e.as_slice(),
        aex_e.as_slice(),
        aey_e.as_slice(),
        aez_e.as_slice(),
    );
    let term_b = lift_term_3d_compressed(
        cda_e.as_slice(),
        bex_e.as_slice(),
        bey_e.as_slice(),
        bez_e.as_slice(),
    );
    let term_c = lift_term_3d_compressed(
        dab_e.as_slice(),
        cex_e.as_slice(),
        cey_e.as_slice(),
        cez_e.as_slice(),
    );
    let term_d = lift_term_3d_compressed(
        abc_e.as_slice(),
        dex_e.as_slice(),
        dey_e.as_slice(),
        dez_e.as_slice(),
    );

    let mut ab_diff = fast_expansion_diff_zeroelim::<128>(term_a.as_slice(), term_b.as_slice());
    ab_diff.compress();

    let mut cd_diff = fast_expansion_diff_zeroelim::<128>(term_c.as_slice(), term_d.as_slice());
    cd_diff.compress();

    let total = fast_expansion_sum_zeroelim::<128>(ab_diff.as_slice(), cd_diff.as_slice());

    total.exact_sign_value()
}

/// Exact Van Oosterom–Strackee signed solid angle subtended by oriented triangle `[a, b, c]`
/// as seen from query point `p` (in steradians, `[-2π, 2π]`).
///
/// Summing over all outward-oriented triangles of a closed watertight 3D surface yields `4π`
/// for points strictly inside and `0` for points strictly outside, handling non-convex domains
/// (spiral inductors, L-shapes, hollow rings, TSV cavities) without ray-edge grazing pathologies.
pub(crate) fn triangle_solid_angle(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ra = sub3(a, p);
    let rb = sub3(b, p);
    let rc = sub3(c, p);

    let la = norm3(ra);
    let lb = norm3(rb);
    let lc = norm3(rc);

    if la == 0.0 || lb == 0.0 || lc == 0.0 {
        return 0.0;
    }

    let num = dot3(ra, cross3(rb, rc));
    let den = la * lb * lc + dot3(ra, rb) * lc + dot3(rb, rc) * la + dot3(rc, ra) * lb;

    2.0 * Float::atan2(num, den)
}

// ---------------------------------------------------------------------------
// 2D & 3D mesh quality diagnostics
// ---------------------------------------------------------------------------

/// Per-element geometric quality metrics for a 2D triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TriQuality {
    /// Positive physical area of the triangle.
    pub area: Area,
    /// Minimum interior angle in degrees `(0, 60]`.
    pub min_angle_deg: f64,
    /// Maximum interior angle in degrees `[60, 180)`.
    pub max_angle_deg: f64,
    /// Shortest edge physical length.
    pub min_edge: Length,
    /// Longest edge physical length.
    pub max_edge: Length,
    /// Edge-length aspect ratio `max_edge / min_edge >= 1.0`.
    pub aspect_ratio: f64,
}

/// Aggregate geometric quality report across all triangles of a 2D triangular [`Mesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TriMeshQualityReport {
    /// Total number of triangular elements analyzed.
    pub triangle_count: usize,
    /// Number of triangles with non-positive XY orientation (`<= 0`, should be `0`).
    pub inverted_count: usize,
    /// Minimum interior angle across the entire mesh (degrees).
    pub min_angle_deg: f64,
    /// Maximum interior angle across the entire mesh (degrees).
    pub max_angle_deg: f64,
    /// Minimum triangle physical area.
    pub min_area: Area,
    /// Maximum triangle physical area.
    pub max_area: Area,
    /// Shortest edge physical length across the mesh.
    pub min_edge: Length,
    /// Longest edge physical length across the mesh.
    pub max_edge: Length,
    /// Maximum edge-length aspect ratio across all triangles.
    pub max_aspect_ratio: f64,
}

/// Per-element geometric quality metrics for a 3D tetrahedron.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TetQuality {
    /// Signed physical volume (`> 0` for positive right-handed Jacobian).
    pub signed_volume: Volume,
    /// Minimum dihedral angle across all 6 edges, in degrees `(0, 70.53]`.
    pub min_dihedral_deg: f64,
    /// Maximum dihedral angle across all 6 edges, in degrees `[70.53, 180)`.
    pub max_dihedral_deg: f64,
    /// Normalized radius ratio `3 * r_in / R_circ` in `(0, 1]` (`1.0` for regular tetrahedron).
    pub radius_ratio: f64,
    /// Shortest edge physical length across all 6 edges.
    pub min_edge: Length,
    /// Longest edge physical length across all 6 edges.
    pub max_edge: Length,
    /// Edge-length aspect ratio `max_edge / min_edge >= 1.0`.
    pub aspect_ratio: f64,
}

/// Aggregate geometric quality report across all tetrahedra of a 3D tetrahedral [`Mesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TetMeshQualityReport {
    /// Total number of tetrahedral elements analyzed.
    pub tet_count: usize,
    /// Number of tetrahedra with non-positive signed Jacobian volume (`<= 0`, should be `0`).
    pub inverted_count: usize,
    /// Worst (smallest) dihedral angle across all tetrahedra, in degrees.
    pub min_dihedral_deg: f64,
    /// Largest dihedral angle across all tetrahedra, in degrees.
    pub max_dihedral_deg: f64,
    /// Worst (smallest) normalized radius ratio `3 * r_in / R_circ` across all tetrahedra.
    pub min_radius_ratio: f64,
    /// Smallest absolute tetrahedral physical volume.
    pub min_volume: Volume,
    /// Largest absolute tetrahedral physical volume.
    pub max_volume: Volume,
    /// Shortest edge physical length across all tetrahedra.
    pub min_edge: Length,
    /// Longest edge physical length across all tetrahedra.
    pub max_edge: Length,
    /// Largest edge-length aspect ratio `max_edge / min_edge` across all tetrahedra.
    pub max_aspect_ratio: f64,
}

/// Compute exact geometric quality metrics for a 3D triangle `[p0, p1, p2]`.
pub(crate) fn compute_tri_quality(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> Option<TriQuality> {
    let area = triangle_area_si(p0, p1, p2)?;

    let e01 = sub3(p1, p0);
    let e12 = sub3(p2, p1);
    let e20 = sub3(p0, p2);

    let l01 = norm3(e01);
    let l12 = norm3(e12);
    let l20 = norm3(e20);

    let min_e = Float::min(l01, Float::min(l12, l20));
    let max_e = Float::max(l01, Float::max(l12, l20));

    if min_e <= 0.0 || !max_e.is_finite() {
        return None;
    }

    let cos0 = Float::clamp(dot3(e01, sub3(p2, p0)) / (l01 * l20), -1.0, 1.0);
    let cos1 = Float::clamp(dot3(sub3(p0, p1), e12) / (l01 * l12), -1.0, 1.0);
    let cos2 = Float::clamp(dot3(sub3(p1, p2), e20) / (l12 * l20), -1.0, 1.0);

    let a0 = Elementary::acos(cos0) * RAD_TO_DEG;
    let a1 = Elementary::acos(cos1) * RAD_TO_DEG;
    let a2 = Elementary::acos(cos2) * RAD_TO_DEG;

    let min_angle_deg = Float::min(a0, Float::min(a1, a2));
    let max_angle_deg = Float::max(a0, Float::max(a1, a2));

    Some(TriQuality {
        area: Area::from_si(area),
        min_angle_deg,
        max_angle_deg,
        min_edge: Length::from_si(min_e),
        max_edge: Length::from_si(max_e),
        aspect_ratio: max_e / min_e,
    })
}

/// Compute exact geometric quality metrics (signed volume, all 6 dihedral angles, radius ratio,
/// edge lengths, and aspect ratio) for tetrahedron `[p0, p1, p2, p3]`.
pub(crate) fn compute_tet_quality(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    p3: [f64; 3],
) -> Option<TetQuality> {
    let signed_vol = tet_signed_volume_si(p0, p1, p2, p3)?;
    let abs_vol = Magnitude::abs(signed_vol);

    let edges = [
        norm3(sub3(p1, p0)),
        norm3(sub3(p2, p0)),
        norm3(sub3(p3, p0)),
        norm3(sub3(p2, p1)),
        norm3(sub3(p3, p1)),
        norm3(sub3(p3, p2)),
    ];

    let mut min_e = f64::INFINITY;
    let mut max_e = 0.0_f64;

    for l in edges {
        min_e = Float::min(min_e, l);
        max_e = Float::max(max_e, l);
    }

    if min_e <= 0.0 || !max_e.is_finite() {
        return None;
    }

    // Outward face normals (flipped if tet is negatively oriented so normals always point outward).
    let sign = if signed_vol >= 0.0 { 1.0 } else { -1.0 };

    // For positively oriented [p0, p1, p2, p3]:
    // face opp p0: [p1, p2, p3] -> (p2-p1) x (p3-p1) points outward
    // face opp p1: [p0, p3, p2] -> (p3-p0) x (p2-p0) points outward
    // face opp p2: [p0, p1, p3] -> (p1-p0) x (p3-p0) points outward
    // face opp p3: [p0, p2, p1] -> (p2-p0) x (p1-p0) points outward
    let raw_normals = [
        cross3(sub3(p2, p1), sub3(p3, p1)).map(|v| sign * v),
        cross3(sub3(p3, p0), sub3(p2, p0)).map(|v| sign * v),
        cross3(sub3(p1, p0), sub3(p3, p0)).map(|v| sign * v),
        cross3(sub3(p2, p0), sub3(p1, p0)).map(|v| sign * v),
    ];

    let mut unit_normals = [[0.0_f64; 3]; 4];
    let mut area_sum = 0.0_f64;

    for i in 0..4 {
        let double_area = norm3(raw_normals[i]);

        if !double_area.is_finite() || double_area <= 0.0 {
            return None;
        }

        area_sum += 0.5 * double_area;
        unit_normals[i] = raw_normals[i].map(|v| v / double_area);
    }

    let mut min_dihedral_deg = 180.0_f64;
    let mut max_dihedral_deg = 0.0_f64;

    for i in 0..4 {
        for j in (i + 1)..4 {
            let cos_theta = Float::clamp(-dot3(unit_normals[i], unit_normals[j]), -1.0, 1.0);
            let deg = Elementary::acos(cos_theta) * RAD_TO_DEG;

            min_dihedral_deg = Float::min(min_dihedral_deg, deg);
            max_dihedral_deg = Float::max(max_dihedral_deg, deg);
        }
    }

    // Exact circumradius via Crelle's formula:
    //   R = sqrt(p*(p - a*a')*(p - b*b')*(p - c*c')) / (6 * V)
    // where (a, a'), (b, b'), (c, c') are the 3 opposite edge pairs.
    let aa = edges[0] * edges[5]; // (01) * (23)
    let bb = edges[1] * edges[4]; // (02) * (13)
    let cc = edges[2] * edges[3]; // (03) * (12)
    let semi = 0.5 * (aa + bb + cc);
    let crelle_sq = Float::max(0.0, semi * (semi - aa) * (semi - bb) * (semi - cc));
    let circumradius = Elementary::sqrt(crelle_sq) / (6.0 * abs_vol);
    let inradius = 3.0 * abs_vol / area_sum;

    let radius_ratio = if circumradius > 0.0 && circumradius.is_finite() {
        Float::clamp(3.0 * inradius / circumradius, 0.0, 1.0)
    } else {
        0.0
    };

    Some(TetQuality {
        signed_volume: Volume::from_si(signed_vol),
        min_dihedral_deg,
        max_dihedral_deg,
        radius_ratio,
        min_edge: Length::from_si(min_e),
        max_edge: Length::from_si(max_e),
        aspect_ratio: max_e / min_e,
    })
}

/// Compute aggregate geometric quality diagnostics for a 2D triangular [`Mesh`].
///
/// # Errors
///
/// Returns [`MeshError::UnsupportedCellKind`] if any cell is not a [`crate::CellKind::Triangle`],
/// or [`MeshError::DegenerateCell`] if any triangle is degenerate.
pub fn tri_quality_report<F>(mesh: &Mesh<F>) -> Result<TriMeshQualityReport, MeshError> {
    let vertices = mesh.vertices();

    let mut inverted_count = 0_usize;
    let mut min_angle_deg = 180.0_f64;
    let mut max_angle_deg = 0.0_f64;
    let mut min_area = f64::INFINITY;
    let mut max_area = 0.0_f64;
    let mut min_edge = f64::INFINITY;
    let mut max_edge = 0.0_f64;
    let mut max_aspect_ratio = 0.0_f64;

    for (cell_index, cell) in mesh.cells().iter().enumerate() {
        let [i0, i1, i2] = match cell.vertices {
            CellVertices::Triangle(idx) => idx,
            _ => {
                return Err(MeshError::UnsupportedCellKind {
                    expected: "Triangle",
                    actual: cell.kind(),
                });
            }
        };

        let p0 = point_si(vertices[i0]);
        let p1 = point_si(vertices[i1]);
        let p2 = point_si(vertices[i2]);

        if orient2d_exact([p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]) <= 0.0 {
            inverted_count += 1;
        }

        let q = compute_tri_quality(p0, p1, p2).ok_or(MeshError::DegenerateCell { cell_index })?;

        min_angle_deg = Float::min(min_angle_deg, q.min_angle_deg);
        max_angle_deg = Float::max(max_angle_deg, q.max_angle_deg);
        min_area = Float::min(min_area, q.area.into_si());
        max_area = Float::max(max_area, q.area.into_si());
        min_edge = Float::min(min_edge, q.min_edge.into_si());
        max_edge = Float::max(max_edge, q.max_edge.into_si());
        max_aspect_ratio = Float::max(max_aspect_ratio, q.aspect_ratio);
    }

    Ok(TriMeshQualityReport {
        triangle_count: mesh.cell_count(),
        inverted_count,
        min_angle_deg,
        max_angle_deg,
        min_area: Area::from_si(min_area),
        max_area: Area::from_si(max_area),
        min_edge: Length::from_si(min_edge),
        max_edge: Length::from_si(max_edge),
        max_aspect_ratio,
    })
}

/// Compute aggregate geometric quality diagnostics for a 3D tetrahedral [`Mesh`].
///
/// # Errors
///
/// Returns [`MeshError::UnsupportedCellKind`] if any cell is not a
/// [`crate::CellKind::Tetrahedron`], or [`MeshError::DegenerateCell`] if any tetrahedron is
/// degenerate.
pub fn tet_quality_report<F>(mesh: &Mesh<F>) -> Result<TetMeshQualityReport, MeshError> {
    let vertices = mesh.vertices();

    let mut inverted_count = 0_usize;
    let mut min_dihedral_deg = 180.0_f64;
    let mut max_dihedral_deg = 0.0_f64;
    let mut min_radius_ratio = 1.0_f64;
    let mut min_volume = f64::INFINITY;
    let mut max_volume = 0.0_f64;
    let mut min_edge = f64::INFINITY;
    let mut max_edge = 0.0_f64;
    let mut max_aspect_ratio = 0.0_f64;

    for (cell_index, cell) in mesh.cells().iter().enumerate() {
        let [i0, i1, i2, i3] = match cell.vertices {
            CellVertices::Tetrahedron(idx) => idx,
            _ => {
                return Err(MeshError::UnsupportedCellKind {
                    expected: "Tetrahedron",
                    actual: cell.kind(),
                });
            }
        };

        let p0 = point_si(vertices[i0]);
        let p1 = point_si(vertices[i1]);
        let p2 = point_si(vertices[i2]);
        let p3 = point_si(vertices[i3]);

        if orient3d_exact(p0, p1, p2, p3) <= 0.0 {
            inverted_count += 1;
        }

        let q =
            compute_tet_quality(p0, p1, p2, p3).ok_or(MeshError::DegenerateCell { cell_index })?;

        let abs_v = Magnitude::abs(q.signed_volume.into_si());

        min_dihedral_deg = Float::min(min_dihedral_deg, q.min_dihedral_deg);
        max_dihedral_deg = Float::max(max_dihedral_deg, q.max_dihedral_deg);
        min_radius_ratio = Float::min(min_radius_ratio, q.radius_ratio);
        min_volume = Float::min(min_volume, abs_v);
        max_volume = Float::max(max_volume, abs_v);
        min_edge = Float::min(min_edge, q.min_edge.into_si());
        max_edge = Float::max(max_edge, q.max_edge.into_si());
        max_aspect_ratio = Float::max(max_aspect_ratio, q.aspect_ratio);
    }

    Ok(TetMeshQualityReport {
        tet_count: mesh.cell_count(),
        inverted_count,
        min_dihedral_deg,
        max_dihedral_deg,
        min_radius_ratio,
        min_volume: Volume::from_si(min_volume),
        max_volume: Volume::from_si(max_volume),
        min_edge: Length::from_si(min_edge),
        max_edge: Length::from_si(max_edge),
        max_aspect_ratio,
    })
}

/// Canonical squared length of undirected edge `[u, v]` evaluated in canonical index order so
/// every adjacent cell computes bit-identical IEEE-754 bits.
#[inline]
pub(crate) fn canonical_edge_len_sq(pts: &[[f64; 3]], u: usize, v: usize) -> f64 {
    let [a, b] = canonical_edge(u, v);
    let d = sub3(pts[b], pts[a]);

    dot3(d, d)
}

/// Deterministic strict total order on edges by `(canonical_len_sq, canonical_pair)` so Rivara
/// longest-edge propagation paths are provably acyclic and agree identically across all adjacent
/// cells sharing an edge.
#[inline]
pub(crate) fn compare_edge_length_tiebreak(
    len_sq_a: f64,
    edge_a: [usize; 2],
    len_sq_b: f64,
    edge_b: [usize; 2],
) -> Ordering {
    let ca = canonical_edge(edge_a[0], edge_a[1]);
    let cb = canonical_edge(edge_b[0], edge_b[1]);

    len_sq_a.total_cmp(&len_sq_b).then_with(|| ca.cmp(&cb))
}

/// Canonical undirected edge `[min(u, v), max(u, v)]`.
#[inline]
pub(crate) const fn canonical_edge(u: usize, v: usize) -> [usize; 2] {
    if u < v { [u, v] } else { [v, u] }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;
    use core::cmp::Ordering;

    use super::{
        StackExp, fast_expansion_sum_zeroelim, incircle2d_exact, incircle2d_exact_slow,
        insphere3d_exact, insphere3d_exact_slow, orient2d_exact, orient3d_det, orient3d_exact,
        orient3d_exact_slow, scale_expansion_zeroelim, two_prod,
    };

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
}
