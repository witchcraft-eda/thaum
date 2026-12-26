//! 2D geometric helpers, exact point-in-polygon predicate, triangle metrics, circumcenter,
//! segment intersection, and Planar Straight-Line Graph (PSLG) preprocessing.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use thaum::{Elementary, Float, Magnitude};

use super::{ConstrainedEdgeMap, EDGE_HOLE, EDGE_INTERNAL, EDGE_OUTER};
use crate::generate::predicates::{canonical_edge, orient2d_exact};
use crate::mesh::{DEGENERACY_REL_TOL, MeshError};

const RAD_TO_DEG: f64 = 180.0 / core::f64::consts::PI;

/// Relative vertex-merging and point-on-segment tolerance during PSLG preprocessing.
const PSLG_MERGE_REL_TOL: f64 = 1e-11;

/// Relative diametral-circle encroachment tolerance avoiding spurious right-angle splits.
pub(super) const ENCROACH_REL_TOL: f64 = 1e-12;

/// Minimum relative double-area threshold (`2 * DEGENERACY_REL_TOL`) protecting
/// [`Mesh::new`](crate::mesh::Mesh::new).
const NON_DEGEN_REL_TOL: f64 = 2.0 * DEGENERACY_REL_TOL;

// ---------------------------------------------------------------------------
// 2D geometric helpers & exact point-in-polygon predicate
// ---------------------------------------------------------------------------

#[inline]
pub(super) fn sub2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
pub(super) fn dot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

#[inline]
pub(super) fn dist_sq2(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];

    dx * dx + dy * dy
}

#[inline]
fn norm2(v: [f64; 2]) -> f64 {
    Float::hypot(v[0], v[1])
}

#[inline]
fn opposite_strict_signs(a: f64, b: f64) -> bool {
    (a > 0.0 && b < 0.0) || (a < 0.0 && b > 0.0)
}

#[inline]
pub(super) fn is_non_degenerate_tri_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let e1 = sub2(b, a);
    let e2 = sub2(c, a);
    let double_area = cross2(e1, e2);
    let scale = norm2(e1) * norm2(e2);

    double_area.is_finite() && scale > 0.0 && double_area > NON_DEGEN_REL_TOL * scale
}

#[inline]
pub(super) fn is_encroached_by(u: [f64; 2], v: [f64; 2], q: [f64; 2]) -> bool {
    let len_sq = dist_sq2(u, v);

    if len_sq <= 0.0 {
        return false;
    }

    let qu = sub2(u, q);
    let qv = sub2(v, q);

    dot2(qu, qv) < -ENCROACH_REL_TOL * len_sq
}

pub(super) fn triangle_circumcenter_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<[f64; 2]> {
    let ax = b[0] - a[0];
    let ay = b[1] - a[1];
    let bx = c[0] - a[0];
    let by = c[1] - a[1];

    let denom = 2.0 * (ax * by - ay * bx);

    if !denom.is_finite() || Magnitude::abs(denom) <= 0.0 {
        return None;
    }

    let a_sq = ax * ax + ay * ay;
    let b_sq = bx * bx + by * by;

    let ux = (by * a_sq - ay * b_sq) / denom;
    let uy = (ax * b_sq - bx * a_sq) / denom;

    let cx = a[0] + ux;
    let cy = a[1] + uy;

    if cx.is_finite() && cy.is_finite() {
        Some([cx, cy])
    } else {
        None
    }
}

#[derive(Clone, Copy)]
pub(super) struct TriMetrics2d {
    pub(super) area: f64,
    pub(super) min_angle_deg: f64,
    pub(super) min_edge: f64,
    pub(super) max_edge: f64,
}

pub(super) fn triangle_metrics_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<TriMetrics2d> {
    let e01 = sub2(b, a);
    let e12 = sub2(c, b);
    let e20 = sub2(a, c);

    let l01 = norm2(e01);
    let l12 = norm2(e12);
    let l20 = norm2(e20);

    let min_edge = Float::min(l01, Float::min(l12, l20));
    let max_edge = Float::max(l01, Float::max(l12, l20));

    if min_edge <= 0.0 || !max_edge.is_finite() {
        return None;
    }

    let double_area = cross2(e01, sub2(c, a));

    if !double_area.is_finite() || double_area <= 0.0 {
        return None;
    }

    let cos0 = Float::clamp(dot2(e01, sub2(c, a)) / (l01 * l20), -1.0, 1.0);
    let cos1 = Float::clamp(dot2(sub2(a, b), e12) / (l01 * l12), -1.0, 1.0);
    let cos2 = Float::clamp(dot2(sub2(b, c), e20) / (l12 * l20), -1.0, 1.0);

    let a0 = Elementary::acos(cos0) * RAD_TO_DEG;
    let a1 = Elementary::acos(cos1) * RAD_TO_DEG;
    let a2 = Elementary::acos(cos2) * RAD_TO_DEG;

    let min_angle_deg = Float::min(a0, Float::min(a1, a2));

    Some(TriMetrics2d {
        area: 0.5 * double_area,
        min_angle_deg,
        min_edge,
        max_edge,
    })
}

pub(super) fn point_in_or_on_tri_exact(a: [f64; 2], b: [f64; 2], c: [f64; 2], p: [f64; 2]) -> bool {
    orient2d_exact(a, b, p) >= 0.0
        && orient2d_exact(b, c, p) >= 0.0
        && orient2d_exact(c, a, p) >= 0.0
}

/// Exact winding-number strict interior test for a simple 2D polygon using [`orient2d_exact`].
///
/// Returns `true` iff `p` lies strictly inside `poly` (points lying on any polygon vertex or
/// edge return `false`). Works identically for counter-clockwise and clockwise simple contours,
/// including non-convex shapes and rays passing through polygon vertices.
pub(crate) fn point_in_polygon_2d(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();

    if n < 3 || !p[0].is_finite() || !p[1].is_finite() {
        return false;
    }

    let mut winding: i32 = 0;

    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];

        let o = orient2d_exact(a, b, p);

        if o == 0.0 {
            let min_x = Float::min(a[0], b[0]);
            let max_x = Float::max(a[0], b[0]);
            let min_y = Float::min(a[1], b[1]);
            let max_y = Float::max(a[1], b[1]);

            if p[0] >= min_x && p[0] <= max_x && p[1] >= min_y && p[1] <= max_y {
                return false;
            }
        }

        if a[1] <= p[1] {
            if b[1] > p[1] && o > 0.0 {
                winding += 1;
            }
        } else if b[1] <= p[1] && o < 0.0 {
            winding -= 1;
        }
    }

    winding != 0
}

#[inline]
pub(super) fn point_in_domain(p: [f64; 2], outer: &[[f64; 2]], holes: &[Vec<[f64; 2]>]) -> bool {
    point_in_polygon_2d(p, outer) && !holes.iter().any(|h| point_in_polygon_2d(p, h))
}

// ---------------------------------------------------------------------------
// Phase 3: Planar Straight-Line Graph (PSLG) preprocessing
// ---------------------------------------------------------------------------

pub(super) struct PslgData {
    pub(super) pts: Vec<[f64; 2]>,
    pub(super) constrained: ConstrainedEdgeMap,
    pub(super) min_c: [f64; 2],
    pub(super) max_c: [f64; 2],
    pub(super) span: f64,
    pub(super) merge_tol: f64,
}

fn get_or_insert_vertex(pts: &mut Vec<[f64; 2]>, p: [f64; 2], merge_tol_sq: f64) -> usize {
    let mut best: Option<(f64, usize)> = None;

    for (idx, &existing) in pts.iter().enumerate() {
        let d_sq = dist_sq2(existing, p);

        if d_sq <= merge_tol_sq {
            let is_closer = match best {
                None => true,
                Some((best_d, _)) => d_sq < best_d,
            };

            if is_closer {
                best = Some((d_sq, idx));
            }
        }
    }

    if let Some((_, idx)) = best {
        return idx;
    }

    let idx = pts.len();
    pts.push(p);

    idx
}

fn point_on_open_segment_param(
    p: [f64; 2],
    a: [f64; 2],
    b: [f64; 2],
    tol: f64,
    tol_sq: f64,
) -> Option<f64> {
    let min_x = Float::min(a[0], b[0]) - tol;
    let max_x = Float::max(a[0], b[0]) + tol;

    if p[0] < min_x || p[0] > max_x {
        return None;
    }

    let min_y = Float::min(a[1], b[1]) - tol;
    let max_y = Float::max(a[1], b[1]) + tol;

    if p[1] < min_y || p[1] > max_y {
        return None;
    }

    let ab = sub2(b, a);
    let len_sq = dot2(ab, ab);

    if len_sq <= 0.0 {
        return None;
    }

    let ap = sub2(p, a);
    let bp = sub2(p, b);
    let da_sq = dot2(ap, ap);
    let db_sq = dot2(bp, bp);

    if da_sq <= tol_sq || db_sq <= tol_sq || da_sq >= len_sq || db_sq >= len_sq {
        return None;
    }

    let t = dot2(ap, ab) / len_sq;

    if !t.is_finite() || t <= 0.0 || t >= 1.0 {
        return None;
    }

    if orient2d_exact(a, b, p) == 0.0 {
        return Some(t);
    }

    let proj = [a[0] + t * ab[0], a[1] + t * ab[1]];

    if dist_sq2(p, proj) <= tol_sq {
        Some(t)
    } else {
        None
    }
}

fn segment_proper_intersection(
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
    d: [f64; 2],
) -> Option<[f64; 2]> {
    let ab_min_x = Float::min(a[0], b[0]);
    let ab_max_x = Float::max(a[0], b[0]);
    let cd_min_x = Float::min(c[0], d[0]);
    let cd_max_x = Float::max(c[0], d[0]);

    if ab_max_x < cd_min_x || cd_max_x < ab_min_x {
        return None;
    }

    let ab_min_y = Float::min(a[1], b[1]);
    let ab_max_y = Float::max(a[1], b[1]);
    let cd_min_y = Float::min(c[1], d[1]);
    let cd_max_y = Float::max(c[1], d[1]);

    if ab_max_y < cd_min_y || cd_max_y < ab_min_y {
        return None;
    }

    let o1 = orient2d_exact(a, b, c);
    let o2 = orient2d_exact(a, b, d);

    if !opposite_strict_signs(o1, o2) {
        return None;
    }

    let o3 = orient2d_exact(c, d, a);
    let o4 = orient2d_exact(c, d, b);

    if !opposite_strict_signs(o3, o4) {
        return None;
    }

    let half_o3 = 0.5 * o3;
    let half_o4 = 0.5 * o4;
    let denom = half_o3 - half_o4;

    if !denom.is_finite() || denom == 0.0 {
        return None;
    }

    let pt = if Magnitude::abs(o3) <= Magnitude::abs(o4) {
        let t = Float::clamp(half_o3 / denom, 0.0, 1.0);
        [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
    } else {
        let s = Float::clamp(-half_o4 / denom, 0.0, 1.0);
        [b[0] + s * (a[0] - b[0]), b[1] + s * (a[1] - b[1])]
    };

    if pt[0].is_finite() && pt[1].is_finite() {
        Some(pt)
    } else {
        None
    }
}

fn split_segments_at_vertices(
    pts: &[[f64; 2]],
    edges: &mut ConstrainedEdgeMap,
    tol: f64,
    tol_sq: f64,
) -> bool {
    let mut changed = false;
    let mut next_edges: ConstrainedEdgeMap = BTreeMap::new();

    for (&[u, v], &flags) in edges.iter() {
        let a = pts[u];
        let b = pts[v];
        let mut splits: Vec<(f64, usize)> = Vec::new();

        for (w, &pw) in pts.iter().enumerate() {
            if w == u || w == v {
                continue;
            }

            if let Some(t) = point_on_open_segment_param(pw, a, b, tol, tol_sq) {
                splits.push((t, w));
            }
        }

        if splits.is_empty() {
            *next_edges.entry([u, v]).or_insert(0) |= flags;
            continue;
        }

        changed = true;
        splits.sort_by(|&(ta, wa), &(tb, wb)| ta.total_cmp(&tb).then_with(|| wa.cmp(&wb)));

        let mut chain: Vec<usize> = Vec::with_capacity(splits.len() + 2);
        chain.push(u);

        for (_, w) in splits {
            if chain.last() != Some(&w) && w != v {
                chain.push(w);
            }
        }

        chain.push(v);

        for pair in chain.windows(2) {
            if pair[0] != pair[1] {
                let ce = canonical_edge(pair[0], pair[1]);
                *next_edges.entry(ce).or_insert(0) |= flags;
            }
        }
    }

    if changed {
        *edges = next_edges;
    }

    changed
}

fn split_crossing_segments(
    pts: &mut Vec<[f64; 2]>,
    edges: &mut ConstrainedEdgeMap,
    merge_tol_sq: f64,
) -> bool {
    let seg_list: Vec<([usize; 2], u8)> = edges.iter().map(|(&e, &f)| (e, f)).collect();
    let m = seg_list.len();
    let mut splits: Vec<Vec<(f64, usize)>> = vec![Vec::new(); m];
    let mut any_split = false;

    for i in 0..m {
        let [u1, v1] = seg_list[i].0;

        for j in (i + 1)..m {
            let [u2, v2] = seg_list[j].0;

            if u1 == u2 || u1 == v2 || v1 == u2 || v1 == v2 {
                continue;
            }

            let a = pts[u1];
            let b = pts[v1];
            let c = pts[u2];
            let d = pts[v2];

            let Some(ix) = segment_proper_intersection(a, b, c, d) else {
                continue;
            };

            let w = get_or_insert_vertex(pts, ix, merge_tol_sq);
            let pw = pts[w];

            if w != u1 && w != v1 {
                let ab = sub2(b, a);
                let len_sq = dot2(ab, ab);
                let t1 = if len_sq > 0.0 {
                    dot2(sub2(pw, a), ab) / len_sq
                } else {
                    0.5
                };

                splits[i].push((t1, w));
                any_split = true;
            }

            if w != u2 && w != v2 {
                let cd = sub2(d, c);
                let len_sq = dot2(cd, cd);
                let t2 = if len_sq > 0.0 {
                    dot2(sub2(pw, c), cd) / len_sq
                } else {
                    0.5
                };

                splits[j].push((t2, w));
                any_split = true;
            }
        }
    }

    if !any_split {
        return false;
    }

    let mut next_edges: ConstrainedEdgeMap = BTreeMap::new();

    for (idx, &([u, v], flags)) in seg_list.iter().enumerate() {
        if splits[idx].is_empty() {
            *next_edges.entry([u, v]).or_insert(0) |= flags;
            continue;
        }

        splits[idx].sort_by(|&(ta, wa), &(tb, wb)| ta.total_cmp(&tb).then_with(|| wa.cmp(&wb)));

        let mut chain: Vec<usize> = Vec::with_capacity(splits[idx].len() + 2);
        chain.push(u);

        for &(_, w) in &splits[idx] {
            if chain.last() != Some(&w) && w != v {
                chain.push(w);
            }
        }

        chain.push(v);

        for pair in chain.windows(2) {
            if pair[0] != pair[1] {
                let ce = canonical_edge(pair[0], pair[1]);
                *next_edges.entry(ce).or_insert(0) |= flags;
            }
        }
    }

    *edges = next_edges;

    true
}

pub(super) fn preprocess_pslg(
    outer_si: &[[f64; 2]],
    holes_si: &[Vec<[f64; 2]>],
    segments_si: &[([f64; 2], [f64; 2])],
    steiners_si: &[[f64; 2]],
) -> Result<PslgData, MeshError> {
    let mut min_c = outer_si[0];
    let mut max_c = outer_si[0];

    let mut update_bbox = |p: [f64; 2]| {
        min_c[0] = Float::min(min_c[0], p[0]);
        min_c[1] = Float::min(min_c[1], p[1]);
        max_c[0] = Float::max(max_c[0], p[0]);
        max_c[1] = Float::max(max_c[1], p[1]);
    };

    for &p in outer_si {
        update_bbox(p);
    }

    for hole in holes_si {
        for &p in hole {
            update_bbox(p);
        }
    }

    for &(a, b) in segments_si {
        update_bbox(a);
        update_bbox(b);
    }

    for &p in steiners_si {
        update_bbox(p);
    }

    let span = Float::max(max_c[0] - min_c[0], max_c[1] - min_c[1]);

    if !span.is_finite() || span <= 0.0 {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    let merge_tol = PSLG_MERGE_REL_TOL * span;
    let merge_tol_sq = merge_tol * merge_tol;

    let mut pts: Vec<[f64; 2]> = Vec::new();
    let mut constrained: ConstrainedEdgeMap = BTreeMap::new();

    // Outer perimeter vertices and constrained edges.
    let mut outer_ids: Vec<usize> = Vec::with_capacity(outer_si.len());

    for &p in outer_si {
        outer_ids.push(get_or_insert_vertex(&mut pts, p, merge_tol_sq));
    }

    for i in 0..outer_ids.len() {
        let u = outer_ids[i];
        let v = outer_ids[(i + 1) % outer_ids.len()];

        if u != v {
            *constrained.entry(canonical_edge(u, v)).or_insert(0) |= EDGE_OUTER;
        }
    }

    // Hole perimeter vertices and constrained edges.
    for hole in holes_si {
        let mut hole_ids: Vec<usize> = Vec::with_capacity(hole.len());

        for &p in hole {
            hole_ids.push(get_or_insert_vertex(&mut pts, p, merge_tol_sq));
        }

        for i in 0..hole_ids.len() {
            let u = hole_ids[i];
            let v = hole_ids[(i + 1) % hole_ids.len()];

            if u != v {
                *constrained.entry(canonical_edge(u, v)).or_insert(0) |= EDGE_HOLE;
            }
        }
    }

    // Internal constrained segments.
    for &(a, b) in segments_si {
        let u = get_or_insert_vertex(&mut pts, a, merge_tol_sq);
        let v = get_or_insert_vertex(&mut pts, b, merge_tol_sq);

        if u != v {
            *constrained.entry(canonical_edge(u, v)).or_insert(0) |= EDGE_INTERNAL;
        }
    }

    // Pre-seeded Steiner points.
    for &p in steiners_si {
        let _ = get_or_insert_vertex(&mut pts, p, merge_tol_sq);
    }

    // Iteratively split segments passing through vertices and resolve all crossing segments.
    let max_passes = 64_usize.saturating_add(constrained.len().saturating_mul(2));

    for _ in 0..max_passes {
        let split_v = split_segments_at_vertices(&pts, &mut constrained, merge_tol, merge_tol_sq);
        let split_x = split_crossing_segments(&mut pts, &mut constrained, merge_tol_sq);

        if !split_v && !split_x {
            break;
        }
    }

    // Final vertex-on-segment cleanup after any last intersection pass.
    let _ = split_segments_at_vertices(&pts, &mut constrained, merge_tol, merge_tol_sq);

    Ok(PslgData {
        pts,
        constrained,
        min_c,
        max_c,
        span,
        merge_tol,
    })
}
