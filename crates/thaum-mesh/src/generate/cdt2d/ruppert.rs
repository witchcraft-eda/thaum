//! Domain exterior/hole filtering, Ruppert encroached-segment and skinny-triangle quality
//! refinement, and output vertex compaction and boundary-face assembly.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;

use thaum::{Elementary, Float};
use thaum_geometry::Point3;

use super::geom::{
    ENCROACH_REL_TOL, dist_sq2, is_encroached_by, point_in_domain, triangle_circumcenter_2d,
    triangle_metrics_2d,
};
use super::triangulation::{CavityQuery, Triangulation2d, tri_edge};
use super::{Cdt2dOptions, Cdt2dResult, ConstrainedEdgeMap, EDGE_HOLE, EDGE_INTERNAL, EDGE_OUTER};
use crate::generate::predicates::{canonical_edge, orient2d_exact, tri_quality_report};
use crate::mesh::{BoundaryFace, Cell, Mesh, MeshError, point_from_si};

/// Default relative minimum feature length stopping Ruppert refinement near acute input corners.
const MIN_FEATURE_REL_TOL: f64 = 1e-8;

// ---------------------------------------------------------------------------
// Phase 6: Domain exterior and hole filtering
// ---------------------------------------------------------------------------

impl Triangulation2d {
    /// Remove all triangles touching super-triangle vertices and all triangles whose centroid is
    /// not strictly inside `outer` or lies inside any hole contour.
    pub(super) fn filter_domain(
        &mut self,
        pts: &[[f64; 2]],
        super_start: usize,
        outer: &[[f64; 2]],
        holes: &[Vec<[f64; 2]>],
    ) {
        let super_end = super_start + 3;

        for tri in &mut self.tris {
            if !tri.alive {
                continue;
            }

            let [a, b, c] = tri.v;

            if (a >= super_start && a < super_end)
                || (b >= super_start && b < super_end)
                || (c >= super_start && c < super_end)
            {
                tri.alive = false;
                continue;
            }

            let pa = pts[a];
            let pb = pts[b];
            let pc = pts[c];
            let centroid = [(pa[0] + pb[0] + pc[0]) / 3.0, (pa[1] + pb[1] + pc[1]) / 3.0];

            if !point_in_domain(centroid, outer, holes) {
                tri.alive = false;
            }
        }

        // Clear neighbor pointers referencing discarded triangles and refresh free list / hint.
        let mut alive_flags: Vec<bool> = Vec::with_capacity(self.tris.len());

        for tri in &self.tris {
            alive_flags.push(tri.alive);
        }

        self.free_list.clear();
        self.hint = None;

        for (tid, tri) in self.tris.iter_mut().enumerate() {
            if !tri.alive {
                tri.n = [None; 3];
                self.free_list.push(tid);
                continue;
            }

            if self.hint.is_none() {
                self.hint = Some(tid);
            }

            for nb_slot in &mut tri.n {
                if let Some(nb) = *nb_slot
                    && !alive_flags[nb]
                {
                    *nb_slot = None;
                }
            }
        }
    }

    /// Prune constrained edges not belonging to any surviving triangle, returning
    /// [`MeshError::EmptyMesh`] if no triangle survives domain filtering.
    pub(super) fn prune_constrained_edges(
        &self,
        constrained: &mut ConstrainedEdgeMap,
    ) -> Result<(), MeshError> {
        let mut surviving_edges: BTreeSet<[usize; 2]> = BTreeSet::new();

        for tri in &self.tris {
            if !tri.alive {
                continue;
            }

            for slot in 0..3 {
                let [a, b] = tri_edge(tri.v, slot);
                surviving_edges.insert(canonical_edge(a, b));
            }
        }

        if surviving_edges.is_empty() {
            return Err(MeshError::EmptyMesh);
        }

        constrained.retain(|edge, _| surviving_edges.contains(edge));

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Phase 7: Ruppert quality refinement
// ---------------------------------------------------------------------------

pub(super) struct RuppertConfig {
    min_angle_deg: f64,
    max_area_si: Option<f64>,
    max_edge_si: Option<f64>,
    max_steiner_points: usize,
    min_feature_len: f64,
    dup_tol_sq: f64,
}

impl RuppertConfig {
    pub(super) fn from_options(
        options: &Cdt2dOptions,
        max_area_si: Option<f64>,
        max_edge_si: Option<f64>,
        span: f64,
        merge_tol: f64,
    ) -> Option<Self> {
        let needs_refinement = options.max_steiner_points > 0
            && (options.min_angle_deg > 0.0 || max_area_si.is_some() || max_edge_si.is_some());

        if !needs_refinement {
            return None;
        }

        let mut min_feature_len = MIN_FEATURE_REL_TOL * span;

        if let Some(max_e) = max_edge_si {
            min_feature_len = Float::min(min_feature_len, 0.01 * max_e);
        }

        if let Some(max_a) = max_area_si {
            min_feature_len = Float::min(min_feature_len, 0.01 * Elementary::sqrt(max_a));
        }

        min_feature_len = Float::max(min_feature_len, 10.0 * merge_tol);

        Some(Self {
            min_angle_deg: options.min_angle_deg,
            max_area_si,
            max_edge_si,
            max_steiner_points: options.max_steiner_points,
            min_feature_len,
            dup_tol_sq: merge_tol * merge_tol,
        })
    }
}

fn find_priority_segment(
    tri: &Triangulation2d,
    pts: &[[f64; 2]],
    constrained: &ConstrainedEdgeMap,
    failed_segments: &BTreeSet<[usize; 2]>,
    cfg: &RuppertConfig,
) -> Option<[usize; 2]> {
    let min_split_len = 2.0 * cfg.min_feature_len;
    let min_split_len_sq = min_split_len * min_split_len;
    let max_edge_limit_sq = cfg
        .max_edge_si
        .map(|lim| (lim * (1.0 + ENCROACH_REL_TOL)) * (lim * (1.0 + ENCROACH_REL_TOL)));

    let mut best: Option<(f64, [usize; 2])> = None;

    for t in &tri.tris {
        if !t.alive {
            continue;
        }

        for slot in 0..3 {
            let [a, b] = tri_edge(t.v, slot);
            let ce = canonical_edge(a, b);

            if !constrained.contains_key(&ce) || failed_segments.contains(&ce) {
                continue;
            }

            let len_sq = dist_sq2(pts[ce[0]], pts[ce[1]]);

            if len_sq <= min_split_len_sq {
                continue;
            }

            let opp = t.v[slot];
            let encroached = is_encroached_by(pts[ce[0]], pts[ce[1]], pts[opp]);
            let too_long = max_edge_limit_sq.is_some_and(|lim_sq| len_sq > lim_sq);

            if !encroached && !too_long {
                continue;
            }

            let is_better = match best {
                None => true,
                Some((best_len_sq, best_ce)) => {
                    len_sq > best_len_sq || (len_sq == best_len_sq && ce < best_ce)
                }
            };

            if is_better {
                best = Some((len_sq, ce));
            }
        }
    }

    best.map(|(_, ce)| ce)
}

#[derive(Clone, Copy)]
struct WorstTriCandidate {
    score: f64,
    area: f64,
    tid: usize,
    verts: [usize; 3],
}

fn find_worst_triangle(
    tri: &Triangulation2d,
    pts: &[[f64; 2]],
    skipped_tris: &BTreeSet<[usize; 3]>,
    cfg: &RuppertConfig,
) -> Option<(usize, [usize; 3])> {
    let mut best: Option<WorstTriCandidate> = None;

    for (tid, t) in tri.tris.iter().enumerate() {
        if !t.alive || skipped_tris.contains(&t.v) {
            continue;
        }

        let [v0, v1, v2] = t.v;
        let Some(m) = triangle_metrics_2d(pts[v0], pts[v1], pts[v2]) else {
            continue;
        };

        if m.min_edge <= cfg.min_feature_len {
            continue;
        }

        let mut score = 0.0_f64;

        if cfg.min_angle_deg > 0.0 && m.min_angle_deg < cfg.min_angle_deg {
            let angle_score = (cfg.min_angle_deg - m.min_angle_deg) / cfg.min_angle_deg + 1.0;
            score = Float::max(score, angle_score);
        }

        if let Some(max_a) = cfg.max_area_si
            && m.area > max_a
        {
            score = Float::max(score, m.area / max_a);
        }

        if let Some(max_e) = cfg.max_edge_si
            && m.max_edge > max_e
        {
            score = Float::max(score, m.max_edge / max_e);
        }

        if score <= 0.0 {
            continue;
        }

        let is_better = match best {
            None => true,
            Some(prev) => {
                score > prev.score
                    || (score == prev.score
                        && (m.area > prev.area || (m.area == prev.area && t.v < prev.verts)))
            }
        };

        if is_better {
            best = Some(WorstTriCandidate {
                score,
                area: m.area,
                tid,
                verts: t.v,
            });
        }
    }

    best.map(|cand| (cand.tid, cand.verts))
}

fn find_first_crossed_constrained_edge(
    pts: &[[f64; 2]],
    constrained: &ConstrainedEdgeMap,
    start: [f64; 2],
    end: [f64; 2],
) -> Option<[usize; 2]> {
    let mut best: Option<(f64, [usize; 2])> = None;

    for &edge in constrained.keys() {
        let a = pts[edge[0]];
        let b = pts[edge[1]];

        let o1 = orient2d_exact(start, end, a);
        let o2 = orient2d_exact(start, end, b);

        if (o1 > 0.0 && o2 > 0.0) || (o1 < 0.0 && o2 < 0.0) {
            continue;
        }

        let o3 = orient2d_exact(a, b, start);
        let o4 = orient2d_exact(a, b, end);

        if !((o3 > 0.0 && o4 <= 0.0) || (o3 < 0.0 && o4 >= 0.0)) {
            continue;
        }

        let half_o3 = 0.5 * o3;
        let half_o4 = 0.5 * o4;
        let denom = half_o3 - half_o4;

        if !denom.is_finite() || denom == 0.0 {
            continue;
        }

        let t = half_o3 / denom;

        if !t.is_finite() || t <= 0.0 || t > 1.0 {
            continue;
        }

        let is_closer = match best {
            None => true,
            Some((best_t, best_e)) => t < best_t || (t == best_t && edge < best_e),
        };

        if is_closer {
            best = Some((t, edge));
        }
    }

    best.map(|(_, edge)| edge)
}

fn try_split_constrained_edge(
    tri: &mut Triangulation2d,
    pts: &mut Vec<[f64; 2]>,
    constrained: &mut ConstrainedEdgeMap,
    edge: [usize; 2],
) -> bool {
    let [u, v] = edge;
    let pu = pts[u];
    let pv = pts[v];
    let mid = [f64::midpoint(pu[0], pv[0]), f64::midpoint(pu[1], pv[1])];

    if !mid[0].is_finite() || !mid[1].is_finite() || mid == pu || mid == pv {
        return false;
    }

    let m_idx = pts.len();
    pts.push(mid);

    if tri.insert_point_bowyer_watson(pts, m_idx, constrained, Some(edge), true) {
        let flags = constrained.remove(&edge).unwrap_or(EDGE_INTERNAL);

        *constrained.entry(canonical_edge(u, m_idx)).or_insert(0) |= flags;
        *constrained.entry(canonical_edge(m_idx, v)).or_insert(0) |= flags;

        true
    } else {
        pts.pop();
        false
    }
}

fn find_blocking_encroached_edge(
    pts: &[[f64; 2]],
    constrained: &ConstrainedEdgeMap,
    failed_segments: &BTreeSet<[usize; 2]>,
    bad_verts: [usize; 3],
    c: [f64; 2],
    min_split_len_sq: f64,
) -> Option<[usize; 2]> {
    let p0 = pts[bad_verts[0]];
    let p1 = pts[bad_verts[1]];
    let p2 = pts[bad_verts[2]];
    let centroid = [(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0];

    if let Some(wall) = find_first_crossed_constrained_edge(pts, constrained, centroid, c)
        && is_encroached_by(pts[wall[0]], pts[wall[1]], c)
        && dist_sq2(pts[wall[0]], pts[wall[1]]) > min_split_len_sq
        && !failed_segments.contains(&wall)
    {
        return Some(wall);
    }

    // Fallback: check whether `c` encroaches any constrained edge of `bad_verts` itself.
    let mut best: Option<(f64, [usize; 2])> = None;

    for slot in 0..3 {
        let [a, b] = tri_edge(bad_verts, slot);
        let ce = canonical_edge(a, b);

        if !constrained.contains_key(&ce) || failed_segments.contains(&ce) {
            continue;
        }

        let len_sq = dist_sq2(pts[ce[0]], pts[ce[1]]);

        if len_sq <= min_split_len_sq || !is_encroached_by(pts[ce[0]], pts[ce[1]], c) {
            continue;
        }

        let is_better = match best {
            None => true,
            Some((best_len_sq, best_ce)) => {
                len_sq > best_len_sq || (len_sq == best_len_sq && ce < best_ce)
            }
        };

        if is_better {
            best = Some((len_sq, ce));
        }
    }

    best.map(|(_, ce)| ce)
}

pub(super) fn refine_ruppert(
    tri: &mut Triangulation2d,
    pts: &mut Vec<[f64; 2]>,
    constrained: &mut ConstrainedEdgeMap,
    outer: &[[f64; 2]],
    holes: &[Vec<[f64; 2]>],
    cfg: &RuppertConfig,
) {
    let min_split_len = 2.0 * cfg.min_feature_len;
    let min_split_len_sq = min_split_len * min_split_len;

    let mut failed_segments: BTreeSet<[usize; 2]> = BTreeSet::new();
    let mut skipped_tris: BTreeSet<[usize; 3]> = BTreeSet::new();

    let mut inserted = 0_usize;
    let max_loop_iters = cfg
        .max_steiner_points
        .saturating_mul(4)
        .saturating_add(tri.tris.len().saturating_mul(4))
        .saturating_add(256);

    for _ in 0..max_loop_iters {
        if inserted >= cfg.max_steiner_points {
            break;
        }

        // Priority 1: split encroached or oversized constrained segments at their exact midpoint.
        if let Some(edge) = find_priority_segment(tri, pts, constrained, &failed_segments, cfg) {
            if try_split_constrained_edge(tri, pts, constrained, edge) {
                inserted += 1;
                skipped_tris.clear();
            } else {
                failed_segments.insert(edge);
            }

            continue;
        }

        // Priority 2: refine the worst triangle violating angle, area, or edge-length bounds.
        let Some((bad_tid, bad_verts)) = find_worst_triangle(tri, pts, &skipped_tris, cfg) else {
            break;
        };

        let [v0, v1, v2] = bad_verts;
        let Some(c) = triangle_circumcenter_2d(pts[v0], pts[v1], pts[v2]) else {
            skipped_tris.insert(bad_verts);
            continue;
        };

        // If `c` falls outside the domain or lies on a constrained edge, split any encroached
        // blocking constrained edge instead.
        let seeds_opt = if point_in_domain(c, outer, holes) {
            tri.collect_seed_triangles(pts, c, constrained, None)
        } else {
            None
        };

        let Some(seeds) = seeds_opt else {
            if let Some(wall) = find_blocking_encroached_edge(
                pts,
                constrained,
                &failed_segments,
                bad_verts,
                c,
                min_split_len_sq,
            ) {
                if try_split_constrained_edge(tri, pts, constrained, wall) {
                    inserted += 1;
                    skipped_tris.clear();
                } else {
                    failed_segments.insert(wall);
                    skipped_tris.insert(bad_verts);
                }
            } else {
                skipped_tris.insert(bad_verts);
            }

            continue;
        };

        let seed_set: BTreeSet<usize> = seeds.iter().copied().collect();
        let raw_cavity = tri.expand_cavity_bfs(pts, c, &seeds, constrained, None);

        // If a constrained wall separates `bad_tid` from `c` (for example across a narrow gap in
        // a spiral or C-shape), handle the separating wall rather than inserting into a
        // disconnected region.
        if !raw_cavity.contains(&bad_tid) {
            if let Some(wall) = find_blocking_encroached_edge(
                pts,
                constrained,
                &failed_segments,
                bad_verts,
                c,
                min_split_len_sq,
            ) {
                if try_split_constrained_edge(tri, pts, constrained, wall) {
                    inserted += 1;
                    skipped_tris.clear();
                } else {
                    failed_segments.insert(wall);
                    skipped_tris.insert(bad_verts);
                }
            } else {
                skipped_tris.insert(bad_verts);
            }

            continue;
        }

        // Check whether `c` encroaches any visible constrained edge bordering `raw_cavity`.
        let mut best_encroached: Option<(f64, [usize; 2])> = None;
        let mut blocked_by_tiny_segment = false;

        for &tid in &raw_cavity {
            let t = tri.tris[tid];

            for slot in 0..3 {
                let [a, b] = tri_edge(t.v, slot);
                let ce = canonical_edge(a, b);

                if !constrained.contains_key(&ce) {
                    continue;
                }

                if !is_encroached_by(pts[ce[0]], pts[ce[1]], c) {
                    continue;
                }

                let len_sq = dist_sq2(pts[ce[0]], pts[ce[1]]);

                if len_sq <= min_split_len_sq || failed_segments.contains(&ce) {
                    blocked_by_tiny_segment = true;
                    continue;
                }

                let is_better = match best_encroached {
                    None => true,
                    Some((best_len_sq, best_ce)) => {
                        len_sq > best_len_sq || (len_sq == best_len_sq && ce < best_ce)
                    }
                };

                if is_better {
                    best_encroached = Some((len_sq, ce));
                }
            }
        }

        if let Some((_, enc_edge)) = best_encroached {
            if try_split_constrained_edge(tri, pts, constrained, enc_edge) {
                inserted += 1;
                skipped_tris.clear();
            } else {
                failed_segments.insert(enc_edge);
                skipped_tris.insert(bad_verts);
            }

            continue;
        }

        if blocked_by_tiny_segment {
            skipped_tris.insert(bad_verts);
            continue;
        }

        // Reject `c` if it duplicates any existing vertex on the cavity.
        let mut duplicates_vertex = false;

        for &tid in &raw_cavity {
            for v in tri.tris[tid].v {
                if dist_sq2(pts[v], c) <= cfg.dup_tol_sq {
                    duplicates_vertex = true;
                    break;
                }
            }

            if duplicates_vertex {
                break;
            }
        }

        if duplicates_vertex {
            skipped_tris.insert(bad_verts);
            continue;
        }

        let query = CavityQuery {
            pts,
            p: c,
            constrained,
            split_edge: None,
            check_non_degen: true,
        };

        let Some((cavity, boundary)) = tri.shrink_cavity_to_star(&query, &seed_set, raw_cavity)
        else {
            skipped_tris.insert(bad_verts);
            continue;
        };

        if !cavity.contains(&bad_tid) {
            skipped_tris.insert(bad_verts);
            continue;
        }

        let c_idx = pts.len();
        pts.push(c);

        let mut new_tris: Vec<[usize; 3]> = Vec::with_capacity(boundary.len());

        for ([a, b], _) in boundary {
            new_tris.push([a, b, c_idx]);
        }

        let dead_tris: Vec<usize> = cavity.into_iter().collect();
        let _ = tri.replace_cavity(&dead_tris, &new_tris);

        inserted += 1;
        skipped_tris.clear();
    }
}

// ---------------------------------------------------------------------------
// Phase 8: Vertex compaction, boundary face assembly, and mesh validation
// ---------------------------------------------------------------------------

pub(super) fn assemble_cdt_result<F>(
    triangulation: &Triangulation2d,
    pts: &[[f64; 2]],
    constrained: &ConstrainedEdgeMap,
    z_si: f64,
    options: &Cdt2dOptions,
) -> Result<Cdt2dResult<F>, MeshError> {
    let mut used = vec![false; pts.len()];
    let mut surviving_tris: Vec<[usize; 3]> = Vec::new();

    for tri in &triangulation.tris {
        if tri.alive {
            let [a, b, c] = tri.v;

            used[a] = true;
            used[b] = true;
            used[c] = true;

            surviving_tris.push([a, b, c]);
        }
    }

    if surviving_tris.is_empty() {
        return Err(MeshError::EmptyMesh);
    }

    let mut remap: Vec<Option<usize>> = vec![None; pts.len()];
    let mut vertices: Vec<Point3<F>> = Vec::new();

    for (old_idx, &is_used) in used.iter().enumerate() {
        if is_used {
            let new_idx = vertices.len();
            remap[old_idx] = Some(new_idx);

            vertices.push(point_from_si([pts[old_idx][0], pts[old_idx][1], z_si]));
        }
    }

    let mut cells: Vec<Cell> = Vec::with_capacity(surviving_tris.len());
    let mut edge_half_edges: BTreeMap<[usize; 2], Vec<[usize; 2]>> = BTreeMap::new();

    for &[a, b, c] in &surviving_tris {
        let na = remap[a].ok_or(MeshError::EmptyMesh)?;
        let nb = remap[b].ok_or(MeshError::EmptyMesh)?;
        let nc = remap[c].ok_or(MeshError::EmptyMesh)?;

        cells.push(Cell::triangle([na, nb, nc], options.region));

        for [u, v] in [[na, nb], [nb, nc], [nc, na]] {
            edge_half_edges
                .entry(canonical_edge(u, v))
                .or_default()
                .push([u, v]);
        }
    }

    let mut constrained_edges: Vec<[usize; 2]> = Vec::new();
    let mut boundary_faces: Vec<BoundaryFace> = Vec::new();

    for (&[old_u, old_v], &flags) in constrained {
        let (Some(nu), Some(nv)) = (remap[old_u], remap[old_v]) else {
            continue;
        };

        let ce = canonical_edge(nu, nv);

        let Some(half_edges) = edge_half_edges.get(&ce) else {
            continue;
        };

        constrained_edges.push(ce);

        let directed = if half_edges.len() == 1 {
            half_edges[0]
        } else {
            ce
        };

        if (flags & EDGE_OUTER) != 0 {
            boundary_faces.push(BoundaryFace::edge(directed, options.boundary_tag));
        } else if (flags & EDGE_HOLE) != 0 {
            boundary_faces.push(BoundaryFace::edge(directed, options.hole_boundary_tag));
        }
    }

    constrained_edges.sort_unstable();
    constrained_edges.dedup();

    let mesh = Mesh::new(vertices, cells, boundary_faces)?;
    let quality = tri_quality_report(&mesh)?;

    Ok(Cdt2dResult {
        mesh,
        constrained_edges,
        quality,
    })
}
