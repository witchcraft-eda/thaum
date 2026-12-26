//! Deterministic constrained edge recovery: crossed-triangle channel walk, exact cavity chain
//! ear-clipping, and constrained Lawson Delaunay restoration.

use alloc::collections::{BTreeSet, VecDeque};
use alloc::vec;
use alloc::vec::Vec;

use super::geom::{dist_sq2, dot2, point_in_or_on_tri_exact, sub2};
use super::triangulation::{Triangulation2d, tri_edge};
use super::{ConstrainedEdgeMap, EDGE_INTERNAL};
use crate::generate::predicates::{canonical_edge, incircle2d_exact, orient2d_exact};
use crate::mesh::MeshError;

/// Triangulate a simple CCW cavity polygon ring into strictly CCW triangles using exact
/// [`orient2d_exact`] ear clipping.
fn triangulate_cavity_polygon(
    pts: &[[f64; 2]],
    mut ring: Vec<usize>,
) -> Result<Vec<[usize; 3]>, MeshError> {
    if ring.len() < 3 {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    let mut out: Vec<[usize; 3]> = Vec::with_capacity(ring.len() - 2);

    while ring.len() > 3 {
        let m = ring.len();
        let mut best: Option<(f64, usize, [usize; 3])> = None;

        for pos in 0..m {
            let prev = ring[(pos + m - 1) % m];
            let curr = ring[pos];
            let next = ring[(pos + 1) % m];

            let a = pts[prev];
            let b = pts[curr];
            let c = pts[next];

            let orient = orient2d_exact(a, b, c);

            if orient <= 0.0 {
                continue;
            }

            let mut contains_other = false;

            for &other in &ring {
                if other == prev || other == curr || other == next {
                    continue;
                }

                if point_in_or_on_tri_exact(a, b, c, pts[other]) {
                    contains_other = true;
                    break;
                }
            }

            if contains_other {
                continue;
            }

            let perim_sq = dist_sq2(a, b) + dist_sq2(b, c) + dist_sq2(c, a);
            let quality = if perim_sq > 0.0 {
                orient / perim_sq
            } else {
                0.0
            };

            let is_better = match best {
                None => true,
                Some((best_q, _, _)) => quality > best_q,
            };

            if is_better {
                best = Some((quality, pos, [prev, curr, next]));
            }
        }

        let Some((_, remove_pos, tri)) = best else {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        };

        out.push(tri);
        ring.remove(remove_pos);
    }

    let last = [ring[0], ring[1], ring[2]];

    if orient2d_exact(pts[last[0]], pts[last[1]], pts[last[2]]) <= 0.0 {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    out.push(last);

    Ok(out)
}

#[derive(Clone, Copy)]
struct FlipQuad {
    t1: usize,
    t2: usize,
    u: usize,
    v: usize,
    w1: usize,
    w2: usize,
}

impl Triangulation2d {
    /// Run Lawson Delaunay edge flips strictly on unconstrained interior diagonals of
    /// `cavity_tids`.
    fn lawson_flip_cavity(
        &mut self,
        pts: &[[f64; 2]],
        cavity_tids: Vec<usize>,
        constrained: &ConstrainedEdgeMap,
    ) {
        let mut cavity_set: BTreeSet<usize> = cavity_tids.into_iter().collect();
        let mut queue: VecDeque<[usize; 2]> = VecDeque::new();
        let mut in_queue: BTreeSet<[usize; 2]> = BTreeSet::new();

        for &tid in &cavity_set {
            let tri = self.tris[tid];

            for slot in 0..3 {
                let [u, v] = tri_edge(tri.v, slot);
                let ce = canonical_edge(u, v);

                if constrained.contains_key(&ce) {
                    continue;
                }

                if let Some(nb) = tri.n[slot]
                    && cavity_set.contains(&nb)
                    && tid < nb
                    && in_queue.insert(ce)
                {
                    queue.push_back(ce);
                }
            }
        }

        let max_flips = cavity_set
            .len()
            .saturating_mul(cavity_set.len())
            .saturating_mul(16)
            .saturating_add(64);

        let mut flips = 0_usize;

        while let Some(edge) = queue.pop_front() {
            in_queue.remove(&edge);

            if flips >= max_flips {
                break;
            }

            if constrained.contains_key(&edge) {
                continue;
            }

            // Locate the two alive triangles inside `cavity_set` sharing `edge`.
            let mut found_pair: Option<FlipQuad> = None;

            for &tid in &cavity_set {
                if !self.tris[tid].alive {
                    continue;
                }

                let tri = self.tris[tid];

                for slot in 0..3 {
                    let [u, v] = tri_edge(tri.v, slot);

                    if canonical_edge(u, v) != edge {
                        continue;
                    }

                    let Some(nb) = tri.n[slot] else {
                        continue;
                    };

                    if !cavity_set.contains(&nb) || !self.tris[nb].alive {
                        continue;
                    }

                    let w1 = tri.v[slot];
                    let Some(nb_slot) = self.tris[nb].n.iter().position(|&x| x == Some(tid)) else {
                        continue;
                    };
                    let w2 = self.tris[nb].v[nb_slot];

                    found_pair = Some(FlipQuad {
                        t1: tid,
                        t2: nb,
                        u,
                        v,
                        w1,
                        w2,
                    });
                    break;
                }

                if found_pair.is_some() {
                    break;
                }
            }

            let Some(FlipQuad {
                t1,
                t2,
                u,
                v,
                w1,
                w2,
            }) = found_pair
            else {
                continue;
            };

            let new_diag = canonical_edge(w1, w2);

            if constrained.contains_key(&new_diag) {
                continue;
            }

            // Flip only strictly convex quadrilaterals violating the exact in-circle criterion.
            if orient2d_exact(pts[u], pts[w2], pts[w1]) <= 0.0
                || orient2d_exact(pts[v], pts[w1], pts[w2]) <= 0.0
            {
                continue;
            }

            if incircle2d_exact(pts[u], pts[v], pts[w1], pts[w2]) <= 0.0 {
                continue;
            }

            let added = self.replace_cavity(&[t1, t2], &[[u, w2, w1], [v, w1, w2]]);
            cavity_set.remove(&t1);
            cavity_set.remove(&t2);

            for nt in added {
                cavity_set.insert(nt);
            }

            flips += 1;

            for qe in [
                canonical_edge(u, w2),
                canonical_edge(w2, v),
                canonical_edge(v, w1),
                canonical_edge(w1, u),
            ] {
                if !constrained.contains_key(&qe) && in_queue.insert(qe) {
                    queue.push_back(qe);
                }
            }
        }
    }

    /// Recover a single constrained segment `[a, b]` into the triangulation.
    ///
    /// Returns `Ok(Some(w))` if a strictly collinear mesh vertex `w` lies on the open segment
    /// `(a, b)` so the caller can split `[a, b]` into `[a, w]` and `[w, b]`, or `Ok(None)` once
    /// `[a, b]` is present in the triangulation.
    fn recover_single_edge(
        &mut self,
        pts: &[[f64; 2]],
        a: usize,
        b: usize,
        constrained: &ConstrainedEdgeMap,
    ) -> Result<Option<usize>, MeshError> {
        let target = canonical_edge(a, b);

        if self.edge_exists(target) {
            return Ok(None);
        }

        let pa = pts[a];
        let pb = pts[b];
        let ab = sub2(pb, pa);
        let ab_len_sq = dot2(ab, ab);

        let mut start_tri: Option<(usize, usize, usize)> = None;

        for (tid, tri) in self.tris.iter().enumerate() {
            if !tri.alive {
                continue;
            }

            let Some(pos) = tri.v.iter().position(|&v| v == a) else {
                continue;
            };

            let v1 = tri.v[(pos + 1) % 3];
            let v2 = tri.v[(pos + 2) % 3];

            if v1 == b || v2 == b {
                return Ok(None);
            }

            let o1 = orient2d_exact(pa, pb, pts[v1]);
            let o2 = orient2d_exact(pa, pb, pts[v2]);

            if o1 == 0.0 && dot2(sub2(pts[v1], pa), ab) > 0.0 && dist_sq2(pa, pts[v1]) < ab_len_sq {
                return Ok(Some(v1));
            }

            if o2 == 0.0 && dot2(sub2(pts[v2], pa), ab) > 0.0 && dist_sq2(pa, pts[v2]) < ab_len_sq {
                return Ok(Some(v2));
            }

            if o1 < 0.0 && o2 > 0.0 {
                start_tri = Some((tid, v1, v2));
                break;
            }
        }

        let Some((mut curr, mut v_lower, mut v_upper)) = start_tri else {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        };

        let mut crossed: Vec<usize> = vec![curr];
        let mut lower_chain: Vec<usize> = vec![a, v_lower];
        let mut upper_chain: Vec<usize> = vec![a, v_upper];

        let max_walk = self.tris.len() + 1;

        loop {
            if crossed.len() > max_walk {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            let curr_tri = self.tris[curr];
            let mut exit_slot: Option<usize> = None;

            for slot in 0..3 {
                if tri_edge(curr_tri.v, slot) == [v_lower, v_upper] {
                    exit_slot = Some(slot);
                    break;
                }
            }

            let Some(slot) = exit_slot else {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            };

            let Some(next_tid) = curr_tri.n[slot] else {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            };

            if !self.tris[next_tid].alive {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            crossed.push(next_tid);

            let Some(w) = self.tris[next_tid]
                .v
                .iter()
                .copied()
                .find(|&v| v != v_lower && v != v_upper)
            else {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            };

            if w == b {
                lower_chain.push(b);
                upper_chain.push(b);
                break;
            }

            let o = orient2d_exact(pa, pb, pts[w]);

            if o > 0.0 {
                upper_chain.push(w);
                v_upper = w;
                curr = next_tid;
            } else if o < 0.0 {
                lower_chain.push(w);
                v_lower = w;
                curr = next_tid;
            } else {
                return Ok(Some(w));
            }
        }

        let upper_poly: Vec<usize> = upper_chain.into_iter().rev().collect();

        let mut new_tris = triangulate_cavity_polygon(pts, lower_chain)?;
        let upper_tris = triangulate_cavity_polygon(pts, upper_poly)?;
        new_tris.extend(upper_tris);

        let added = self.replace_cavity(&crossed, &new_tris);
        self.lawson_flip_cavity(pts, added, constrained);

        Ok(None)
    }

    pub(super) fn recover_constrained_edges(
        &mut self,
        pts: &[[f64; 2]],
        constrained: &mut ConstrainedEdgeMap,
    ) -> Result<(), MeshError> {
        let mut pending: VecDeque<[usize; 2]> = constrained.keys().copied().collect();
        let max_steps = pending.len().saturating_mul(8).saturating_add(64);
        let mut steps = 0_usize;

        while let Some([a, b]) = pending.pop_front() {
            if steps >= max_steps {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            steps += 1;

            if let Some(w) = self.recover_single_edge(pts, a, b, constrained)? {
                let flags = constrained
                    .remove(&canonical_edge(a, b))
                    .unwrap_or(EDGE_INTERNAL);

                let e1 = canonical_edge(a, w);
                let e2 = canonical_edge(w, b);

                *constrained.entry(e1).or_insert(0) |= flags;
                *constrained.entry(e2).or_insert(0) |= flags;

                pending.push_front(e2);
                pending.push_front(e1);
            }
        }

        // Verify every constrained segment is present in the triangulation.
        for &edge in constrained.keys() {
            if !self.edge_exists(edge) {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }
        }

        Ok(())
    }
}
