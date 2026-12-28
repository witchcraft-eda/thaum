//! Adaptive exact-sign 2D and 3D geometric predicates (Stages A -> B -> C -> D, 0 heap allocs).

use thaum::{Float, Magnitude};

use crate::mesh::{cross3, dot3, norm3, sub3};

use super::expansion::{
    CCW_ERR_BOUND_A, CCW_ERR_BOUND_B, CCW_ERR_BOUND_C, ICC_ERR_BOUND_A, ICC_ERR_BOUND_B,
    ICC_ERR_BOUND_C, ISP_ERR_BOUND_A, ISP_ERR_BOUND_B, ISP_ERR_BOUND_C, O3D_ERR_BOUND_A,
    O3D_ERR_BOUND_B, O3D_ERR_BOUND_C, RESULT_ERR_BOUND, StackExp, det2_pair_exp, det2_scalar_exp,
    diff_exp, fast_expansion_diff_zeroelim, fast_expansion_sum_zeroelim, lift_term_3d_compressed,
    lift_term_3d_scalar_compressed, minor3_exact_compressed, mul_by_pair, scale_expansion_zeroelim,
    two_diff_tail,
};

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
pub(super) fn incircle2d_exact_slow(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> f64 {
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
pub(super) fn orient3d_det(pa: [f64; 3], pb: [f64; 3], pc: [f64; 3], pd: [f64; 3]) -> f64 {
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
pub(super) fn orient3d_exact_slow(pa: [f64; 3], pb: [f64; 3], pc: [f64; 3], pd: [f64; 3]) -> f64 {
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
pub(super) fn insphere3d_exact_slow(
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    d: [f64; 3],
    e: [f64; 3],
) -> f64 {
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
