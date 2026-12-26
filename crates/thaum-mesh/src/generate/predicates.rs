//! Exact adaptive floating-point geometric predicates and 2D/3D mesh quality diagnostics.
//!
//! All orientation, in-circle, and in-sphere predicates combine a fast floating-point filter with
//! exact Shewchuk non-overlapping expansion arithmetic (`two_sum`, `two_diff`, `two_prod` via FMA)
//! so every geometric decision in 2D CDT, 3D Bowyer–Watson tetrahedralization, boundary recovery,
//! and sliver exudation has a provably exact sign with `#![forbid(unsafe_code)]`.

use alloc::vec::Vec;
use core::cmp::Ordering;

use thaum::f64::{Area, Length, Volume};
use thaum::{Arithmetic, Coordinate, Elementary, Float, Magnitude};

use crate::mesh::{
    CellVertices, Mesh, MeshError, cross3, dot3, norm3, point_si, sub3, tet_signed_volume_si,
    triangle_area_si,
};

const RAD_TO_DEG: f64 = 180.0 / core::f64::consts::PI;

// Conservative Shewchuk-style error filter constants (slightly above exact theoretical bounds to
// guarantee fallback to exact expansion arithmetic whenever rounding could ever affect the sign).
const EPSILON: f64 = f64::EPSILON * 0.5; // 2^-53
const ORIENT2D_ERR_BOUND: f64 = (3.0 + 16.0 * EPSILON) * EPSILON * 4.0;
const INCIRCLE_ERR_BOUND: f64 = (10.0 + 96.0 * EPSILON) * EPSILON * 4.0;
const ORIENT3D_ERR_BOUND: f64 = (7.0 + 56.0 * EPSILON) * EPSILON * 4.0;
const INSPHERE_ERR_BOUND: f64 = (16.0 + 224.0 * EPSILON) * EPSILON * 4.0;

// ---------------------------------------------------------------------------
// Error-free transforms & Shewchuk expansion arithmetic (zero unsafe, no_std)
// ---------------------------------------------------------------------------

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
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let x = a * b;
    let y = Arithmetic::mul_add(a, b, -x);

    (x, y)
}

fn grow_expansion(e: &[f64], b: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(e.len() + 1);
    let mut q = b;

    for &en in e {
        let (new_q, h) = two_sum(q, en);
        q = new_q;

        if h != 0.0 {
            out.push(h);
        }
    }

    if q != 0.0 || out.is_empty() {
        out.push(q);
    }

    out
}

fn expansion_sum(e: &[f64], f: &[f64]) -> Vec<f64> {
    let mut acc = Vec::from(e);

    for &term in f {
        acc = grow_expansion(&acc, term);
    }

    acc
}

fn expansion_diff(e: &[f64], f: &[f64]) -> Vec<f64> {
    let mut acc = Vec::from(e);

    for &term in f {
        acc = grow_expansion(&acc, -term);
    }

    acc
}

fn scale_expansion(e: &[f64], b: f64) -> Vec<f64> {
    if b == 0.0 {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(e.len() * 2);

    let Some((&first, rest)) = e.split_first() else {
        return out;
    };

    let (mut q, h) = two_prod(first, b);

    if h != 0.0 {
        out.push(h);
    }

    for &en in rest {
        let (t, t_lo) = two_prod(en, b);
        let (sum_q, h1) = two_sum(q, t_lo);

        if h1 != 0.0 {
            out.push(h1);
        }

        let (new_q, h2) = two_sum(t, sum_q);
        q = new_q;

        if h2 != 0.0 {
            out.push(h2);
        }
    }

    if q != 0.0 || out.is_empty() {
        out.push(q);
    }

    out
}

fn mul_expansions(e: &[f64], f: &[f64]) -> Vec<f64> {
    let mut acc = Vec::new();

    for &b in f {
        let scaled = scale_expansion(e, b);
        acc = expansion_sum(&acc, &scaled);
    }

    acc
}

fn expansion_estimate(e: &[f64]) -> f64 {
    // Non-overlapping Shewchuk expansions have the property that the most significant non-zero
    // component carries the exact sign of the full sum!
    for &term in e.iter().rev() {
        if term != 0.0 {
            return term;
        }
    }

    0.0
}

#[inline]
fn diff_exp(a: f64, b: f64) -> [f64; 2] {
    let (hi, lo) = two_diff(a, b);
    [lo, hi]
}

fn det2_exp(a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> Vec<f64> {
    let ad = mul_expansions(a, d);
    let bc = mul_expansions(b, c);

    expansion_diff(&ad, &bc)
}

fn sq_norm2_exp(dx: &[f64], dy: &[f64]) -> Vec<f64> {
    let xx = mul_expansions(dx, dx);
    let yy = mul_expansions(dy, dy);

    expansion_sum(&xx, &yy)
}

fn sq_norm3_exp(dx: &[f64], dy: &[f64], dz: &[f64]) -> Vec<f64> {
    let xy = sq_norm2_exp(dx, dy);
    let zz = mul_expansions(dz, dz);

    expansion_sum(&xy, &zz)
}

// ---------------------------------------------------------------------------
// Exact 2D & 3D geometric predicates
// ---------------------------------------------------------------------------

/// Exact-sign 2D orientation determinant `det([b - a, c - a])`.
///
/// Returns a value whose sign is mathematically exact:
/// - `> 0.0` iff `(a, b, c)` is strictly counter-clockwise (CCW),
/// - `< 0.0` iff `(a, b, c)` is strictly clockwise (CW),
/// - `== 0.0` iff `(a, b, c)` are strictly collinear.
pub fn orient2d_exact(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    let det_left = (a[0] - c[0]) * (b[1] - c[1]);
    let det_right = (a[1] - c[1]) * (b[0] - c[0]);
    let det = det_left - det_right;

    let det_sum = Magnitude::abs(det_left) + Magnitude::abs(det_right);

    if det.is_finite() && det_sum.is_finite() && Magnitude::abs(det) > ORIENT2D_ERR_BOUND * det_sum
    {
        return det;
    }

    let acx = diff_exp(a[0], c[0]);
    let acy = diff_exp(a[1], c[1]);
    let bcx = diff_exp(b[0], c[0]);
    let bcy = diff_exp(b[1], c[1]);

    let exact = det2_exp(&acx, &acy, &bcx, &bcy);

    expansion_estimate(&exact)
}

/// Exact-sign 2D in-circle determinant for counter-clockwise triangle `(a, b, c)` and query `d`.
///
/// When `(a, b, c)` is CCW (`orient2d_exact(a, b, c) > 0`):
/// - `> 0.0` iff `d` lies strictly inside the circumcircle of `(a, b, c)`,
/// - `< 0.0` iff `d` lies strictly outside,
/// - `== 0.0` iff `a, b, c, d` are strictly cocircular.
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

    if det.is_finite()
        && permanent.is_finite()
        && Magnitude::abs(det) > INCIRCLE_ERR_BOUND * permanent
    {
        return det;
    }

    let adx_e = diff_exp(a[0], d[0]);
    let ady_e = diff_exp(a[1], d[1]);
    let bdx_e = diff_exp(b[0], d[0]);
    let bdy_e = diff_exp(b[1], d[1]);
    let cdx_e = diff_exp(c[0], d[0]);
    let cdy_e = diff_exp(c[1], d[1]);

    let bc = det2_exp(&bdx_e, &bdy_e, &cdx_e, &cdy_e);
    let ca = det2_exp(&cdx_e, &cdy_e, &adx_e, &ady_e);
    let ab = det2_exp(&adx_e, &ady_e, &bdx_e, &bdy_e);

    let al = sq_norm2_exp(&adx_e, &ady_e);
    let bl = sq_norm2_exp(&bdx_e, &bdy_e);
    let cl = sq_norm2_exp(&cdx_e, &cdy_e);

    let t1 = mul_expansions(&al, &bc);
    let t2 = mul_expansions(&bl, &ca);
    let t3 = mul_expansions(&cl, &ab);

    let s12 = expansion_sum(&t1, &t2);
    let total = expansion_sum(&s12, &t3);

    expansion_estimate(&total)
}

/// Exact-sign 3D orientation determinant `det([b - a, c - a, d - a]) = 6 * V_signed(a, b, c, d)`.
///
/// Matches [`crate::Mesh`]'s right-handed tetrahedron convention:
/// - `> 0.0` iff `[a, b, c, d]` has strictly positive Jacobian volume,
/// - `< 0.0` iff `[a, b, c, d]` is inverted,
/// - `== 0.0` iff `a, b, c, d` are strictly coplanar.
pub fn orient3d_exact(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    let ba_x = b[0] - a[0];
    let ba_y = b[1] - a[1];
    let ba_z = b[2] - a[2];

    let ca_x = c[0] - a[0];
    let ca_y = c[1] - a[1];
    let ca_z = c[2] - a[2];

    let da_x = d[0] - a[0];
    let da_y = d[1] - a[1];
    let da_z = d[2] - a[2];

    let m0 = ca_y * da_z - ca_z * da_y;
    let m1 = ca_z * da_x - ca_x * da_z;
    let m2 = ca_x * da_y - ca_y * da_x;

    let det = ba_x * m0 + ba_y * m1 + ba_z * m2;

    let permanent = Magnitude::abs(ba_x)
        * (Magnitude::abs(ca_y * da_z) + Magnitude::abs(ca_z * da_y))
        + Magnitude::abs(ba_y) * (Magnitude::abs(ca_z * da_x) + Magnitude::abs(ca_x * da_z))
        + Magnitude::abs(ba_z) * (Magnitude::abs(ca_x * da_y) + Magnitude::abs(ca_y * da_x));

    if det.is_finite()
        && permanent.is_finite()
        && Magnitude::abs(det) > ORIENT3D_ERR_BOUND * permanent
    {
        return det;
    }

    let bax_e = diff_exp(b[0], a[0]);
    let bay_e = diff_exp(b[1], a[1]);
    let baz_e = diff_exp(b[2], a[2]);

    let cax_e = diff_exp(c[0], a[0]);
    let cay_e = diff_exp(c[1], a[1]);
    let caz_e = diff_exp(c[2], a[2]);

    let dax_e = diff_exp(d[0], a[0]);
    let day_e = diff_exp(d[1], a[1]);
    let daz_e = diff_exp(d[2], a[2]);

    let m0_e = det2_exp(&cay_e, &caz_e, &day_e, &daz_e);
    let m1_e = det2_exp(&caz_e, &cax_e, &daz_e, &dax_e);
    let m2_e = det2_exp(&cax_e, &cay_e, &dax_e, &day_e);

    let t0 = mul_expansions(&bax_e, &m0_e);
    let t1 = mul_expansions(&bay_e, &m1_e);
    let t2 = mul_expansions(&baz_e, &m2_e);

    let s01 = expansion_sum(&t0, &t1);
    let total = expansion_sum(&s01, &t2);

    expansion_estimate(&total)
}

/// Exact-sign 3D in-sphere determinant for positively oriented tetrahedron `[a, b, c, d]`
/// (`orient3d_exact(a, b, c, d) > 0`) and query point `e`.
///
/// Returns:
/// - `> 0.0` iff `e` lies strictly inside the circumsphere of `[a, b, c, d]`,
/// - `< 0.0` iff `e` lies strictly outside,
/// - `== 0.0` iff `a, b, c, d, e` are strictly cospherical.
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

    let ab = aex * bey - bex * aey;
    let bc = bex * cey - cex * bey;
    let cd = cex * dey - dex * cey;
    let da = dex * aey - aex * dey;
    let ac = aex * cey - cex * aey;
    let bd = bex * dey - dex * bey;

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
    //   det = alift * (-bcd) + blift * cda - clift * dab + dlift * abc
    //   -det = alift * bcd - blift * cda + clift * dab - dlift * abc
    let det = alift * bcd - blift * cda + clift * dab - dlift * abc;

    let aezplus = Magnitude::abs(aez);
    let bezplus = Magnitude::abs(bez);
    let cezplus = Magnitude::abs(cez);
    let dezplus = Magnitude::abs(dez);

    let ab_abs = Magnitude::abs(aex * bey) + Magnitude::abs(bex * aey);
    let bc_abs = Magnitude::abs(bex * cey) + Magnitude::abs(cex * bey);
    let cd_abs = Magnitude::abs(cex * dey) + Magnitude::abs(dex * cey);
    let da_abs = Magnitude::abs(dex * aey) + Magnitude::abs(aex * dey);
    let ac_abs = Magnitude::abs(aex * cey) + Magnitude::abs(cex * aey);
    let bd_abs = Magnitude::abs(bex * dey) + Magnitude::abs(dex * bey);

    let permanent = (cezplus * bd_abs + bezplus * cd_abs + dezplus * bc_abs) * alift
        + (dezplus * ac_abs + cezplus * da_abs + aezplus * cd_abs) * blift
        + (aezplus * bd_abs + dezplus * ab_abs + bezplus * da_abs) * clift
        + (bezplus * ac_abs + aezplus * bc_abs + cezplus * ab_abs) * dlift;

    if det.is_finite()
        && permanent.is_finite()
        && Magnitude::abs(det) > INSPHERE_ERR_BOUND * permanent
    {
        return det;
    }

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

    let ab_e = det2_exp(&aex_e, &aey_e, &bex_e, &bey_e);
    let bc_e = det2_exp(&bex_e, &bey_e, &cex_e, &cey_e);
    let cd_e = det2_exp(&cex_e, &cey_e, &dex_e, &dey_e);
    let da_e = det2_exp(&dex_e, &dey_e, &aex_e, &aey_e);
    let ac_e = det2_exp(&aex_e, &aey_e, &cex_e, &cey_e);
    let bd_e = det2_exp(&bex_e, &bey_e, &dex_e, &dey_e);

    let abc_e = expansion_sum(
        &expansion_diff(
            &mul_expansions(&aez_e, &bc_e),
            &mul_expansions(&bez_e, &ac_e),
        ),
        &mul_expansions(&cez_e, &ab_e),
    );
    let bcd_e = expansion_sum(
        &expansion_diff(
            &mul_expansions(&bez_e, &cd_e),
            &mul_expansions(&cez_e, &bd_e),
        ),
        &mul_expansions(&dez_e, &bc_e),
    );
    let cda_e = expansion_sum(
        &expansion_sum(
            &mul_expansions(&cez_e, &da_e),
            &mul_expansions(&dez_e, &ac_e),
        ),
        &mul_expansions(&aez_e, &cd_e),
    );
    let dab_e = expansion_sum(
        &expansion_sum(
            &mul_expansions(&dez_e, &ab_e),
            &mul_expansions(&aez_e, &bd_e),
        ),
        &mul_expansions(&bez_e, &da_e),
    );

    let alift_e = sq_norm3_exp(&aex_e, &aey_e, &aez_e);
    let blift_e = sq_norm3_exp(&bex_e, &bey_e, &bez_e);
    let clift_e = sq_norm3_exp(&cex_e, &cey_e, &cez_e);
    let dlift_e = sq_norm3_exp(&dex_e, &dey_e, &dez_e);

    let term_a = mul_expansions(&alift_e, &bcd_e);
    let term_b = mul_expansions(&blift_e, &cda_e);
    let term_c = mul_expansions(&clift_e, &dab_e);
    let term_d = mul_expansions(&dlift_e, &abc_e);

    let pos = expansion_sum(&term_a, &term_c);
    let neg = expansion_sum(&term_b, &term_d);
    let total = expansion_diff(&pos, &neg);

    expansion_estimate(&total)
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
