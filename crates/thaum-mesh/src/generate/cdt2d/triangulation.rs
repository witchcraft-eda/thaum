//! Dynamic 2D adjacency triangulation engine, spatial Morton ordering, and exact Bowyer–Watson
//! point insertion with star-shaped cavity validation.

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::vec;
use alloc::vec::Vec;

use thaum::Float;

use super::ConstrainedEdgeMap;
use super::geom::{is_non_degenerate_tri_2d, point_in_or_on_tri_exact};
use crate::generate::predicates::{canonical_edge, incircle2d_exact, orient2d_exact};

/// Finalized star-shaped cavity triangles and ordered boundary half-edges `(edge, owner_tri)`.
type StarCavity = (BTreeSet<usize>, Vec<([usize; 2], usize)>);

// ---------------------------------------------------------------------------
// Spatial Morton ordering for deterministic fast Bowyer–Watson insertion
// ---------------------------------------------------------------------------

#[inline]
fn part1by1(mut x: u32) -> u32 {
    x &= 0x0000_ffff;
    x = (x ^ (x << 8)) & 0x00ff_00ff;
    x = (x ^ (x << 4)) & 0x0f0f_0f0f;
    x = (x ^ (x << 2)) & 0x3333_3333;
    x = (x ^ (x << 1)) & 0x5555_5555;
    x
}

pub(super) fn morton_order(pts: &[[f64; 2]], min_c: [f64; 2], span: f64) -> Vec<usize> {
    let mut keyed: Vec<(u32, usize)> = Vec::with_capacity(pts.len());

    for (idx, &[x, y]) in pts.iter().enumerate() {
        let nx = Float::clamp((x - min_c[0]) / span, 0.0, 1.0);
        let ny = Float::clamp((y - min_c[1]) / span, 0.0, 1.0);

        let ix = (nx * 65_535.0) as u32;
        let iy = (ny * 65_535.0) as u32;
        let code = part1by1(ix) | (part1by1(iy) << 1);

        keyed.push((code, idx));
    }

    keyed.sort_unstable();

    keyed.into_iter().map(|(_, idx)| idx).collect()
}

// ---------------------------------------------------------------------------
// Dynamic 2D adjacency triangulation engine
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(super) struct Tri {
    /// Counter-clockwise vertex indices `[v0, v1, v2]`.
    pub(super) v: [usize; 3],
    /// Opposite neighbor triangle across edge opposite `v[slot]`.
    pub(super) n: [Option<usize>; 3],
    /// Whether this triangle slot is currently active.
    pub(super) alive: bool,
}

/// Directed counter-clockwise edge of triangle `v` opposite vertex slot `opp_slot`.
#[inline]
pub(super) const fn tri_edge(v: [usize; 3], opp_slot: usize) -> [usize; 2] {
    [v[(opp_slot + 1) % 3], v[(opp_slot + 2) % 3]]
}

pub(super) struct CavityQuery<'a> {
    pub(super) pts: &'a [[f64; 2]],
    pub(super) p: [f64; 2],
    pub(super) constrained: &'a ConstrainedEdgeMap,
    pub(super) split_edge: Option<[usize; 2]>,
    pub(super) check_non_degen: bool,
}

pub(super) struct Triangulation2d {
    pub(super) tris: Vec<Tri>,
    pub(super) free_list: Vec<usize>,
    pub(super) hint: Option<usize>,
}

impl Triangulation2d {
    pub(super) fn with_super_triangle(s0: usize, s1: usize, s2: usize) -> Self {
        let tris = vec![Tri {
            v: [s0, s1, s2],
            n: [None; 3],
            alive: true,
        }];

        Self {
            tris,
            free_list: Vec::new(),
            hint: Some(0),
        }
    }

    /// Replace `dead_tris` with `new_tris`, maintaining symmetric neighbor pointers across all
    /// internal and external boundary half-edges.
    pub(super) fn replace_cavity(
        &mut self,
        dead_tris: &[usize],
        new_tris: &[[usize; 3]],
    ) -> Vec<usize> {
        for &tid in dead_tris {
            self.tris[tid].alive = false;
        }

        // Map directed external neighbor half-edge `[b, a]` -> `(nb_tid, nb_slot)`.
        let mut half_edges: BTreeMap<[usize; 2], (usize, usize)> = BTreeMap::new();

        for &tid in dead_tris {
            for slot in 0..3 {
                let Some(nb) = self.tris[tid].n[slot] else {
                    continue;
                };

                if !self.tris[nb].alive {
                    continue;
                }

                if let Some(nb_slot) = self.tris[nb].n.iter().position(|&x| x == Some(tid)) {
                    let nb_edge = tri_edge(self.tris[nb].v, nb_slot);

                    self.tris[nb].n[nb_slot] = None;
                    half_edges.insert(nb_edge, (nb, nb_slot));
                }
            }
        }

        for &tid in dead_tris {
            self.free_list.push(tid);
        }

        let mut added: Vec<usize> = Vec::with_capacity(new_tris.len());

        for &tri_v in new_tris {
            let tid = if let Some(slot) = self.free_list.pop() {
                self.tris[slot] = Tri {
                    v: tri_v,
                    n: [None; 3],
                    alive: true,
                };
                slot
            } else {
                let slot = self.tris.len();

                self.tris.push(Tri {
                    v: tri_v,
                    n: [None; 3],
                    alive: true,
                });

                slot
            };

            added.push(tid);
        }

        for &tid in &added {
            let tri_v = self.tris[tid].v;

            for slot in 0..3 {
                let [a, b] = tri_edge(tri_v, slot);

                if let Some((other_tid, other_slot)) = half_edges.remove(&[b, a]) {
                    self.tris[tid].n[slot] = Some(other_tid);
                    self.tris[other_tid].n[other_slot] = Some(tid);
                } else {
                    half_edges.insert([a, b], (tid, slot));
                }
            }
        }

        if let Some(&first) = added.first() {
            self.hint = Some(first);
        }

        added
    }

    /// Locate an alive triangle containing point `p` (strictly inside or on its boundary) via
    /// directed adjacency walk with exact linear fallback across holes and concave boundaries.
    fn locate_triangle(&self, pts: &[[f64; 2]], p: [f64; 2]) -> Option<usize> {
        let start = match self.hint {
            Some(h) if h < self.tris.len() && self.tris[h].alive => Some(h),
            _ => self.tris.iter().position(|t| t.alive),
        };

        if let Some(mut curr) = start {
            let max_steps = self.tris.len();
            let mut prev: Option<usize> = None;

            for step in 0..max_steps {
                let tri = self.tris[curr];
                let [v0, v1, v2] = tri.v;

                let o = [
                    orient2d_exact(pts[v1], pts[v2], p),
                    orient2d_exact(pts[v2], pts[v0], p),
                    orient2d_exact(pts[v0], pts[v1], p),
                ];

                if o[0] >= 0.0 && o[1] >= 0.0 && o[2] >= 0.0 {
                    return Some(curr);
                }

                let mut next_choice: Option<(f64, usize)> = None;

                for offset in 0..3 {
                    let slot = (step + offset) % 3;

                    if o[slot] >= 0.0 {
                        continue;
                    }

                    let Some(nb) = tri.n[slot] else {
                        continue;
                    };

                    if !self.tris[nb].alive || Some(nb) == prev {
                        continue;
                    }

                    let is_worse = match next_choice {
                        None => true,
                        Some((min_o, _)) => o[slot] < min_o,
                    };

                    if is_worse {
                        next_choice = Some((o[slot], nb));
                    }
                }

                if let Some((_, nb)) = next_choice {
                    prev = Some(curr);
                    curr = nb;
                } else {
                    break;
                }
            }
        }

        for (idx, tri) in self.tris.iter().enumerate() {
            if !tri.alive {
                continue;
            }

            let [v0, v1, v2] = tri.v;

            if point_in_or_on_tri_exact(pts[v0], pts[v1], pts[v2], p) {
                return Some(idx);
            }
        }

        None
    }

    fn find_edge_triangles(&self, edge: [usize; 2]) -> Vec<usize> {
        let mut found = Vec::with_capacity(2);

        for (tid, tri) in self.tris.iter().enumerate() {
            if !tri.alive {
                continue;
            }

            for slot in 0..3 {
                let [a, b] = tri_edge(tri.v, slot);

                if canonical_edge(a, b) == edge {
                    found.push(tid);
                    break;
                }
            }
        }

        found
    }

    pub(super) fn edge_exists(&self, edge: [usize; 2]) -> bool {
        for tri in &self.tris {
            if !tri.alive {
                continue;
            }

            for slot in 0..3 {
                let [a, b] = tri_edge(tri.v, slot);

                if canonical_edge(a, b) == edge {
                    return true;
                }
            }
        }

        false
    }

    pub(super) fn collect_seed_triangles(
        &self,
        pts: &[[f64; 2]],
        p: [f64; 2],
        constrained: &ConstrainedEdgeMap,
        split_edge: Option<[usize; 2]>,
    ) -> Option<Vec<usize>> {
        if let Some(edge) = split_edge {
            let seeds = self.find_edge_triangles(edge);

            return if seeds.is_empty() { None } else { Some(seeds) };
        }

        let seed = self.locate_triangle(pts, p)?;
        let tri = self.tris[seed];

        for &v in &tri.v {
            if pts[v] == p {
                return None;
            }
        }

        let mut seeds = vec![seed];

        for slot in 0..3 {
            let [a, b] = tri_edge(tri.v, slot);

            if orient2d_exact(pts[a], pts[b], p) != 0.0 {
                continue;
            }

            let ce = canonical_edge(a, b);

            if constrained.contains_key(&ce) {
                return None;
            }

            let nb = tri.n[slot]?;

            if !self.tris[nb].alive {
                return None;
            }

            if !seeds.contains(&nb) {
                seeds.push(nb);
            }
        }

        Some(seeds)
    }

    /// Expand the constrained Bowyer–Watson Delaunay cavity from `seeds` via BFS without crossing
    /// any constrained edge other than `split_edge` and without admitting both sides of any other
    /// constrained edge.
    pub(super) fn expand_cavity_bfs(
        &self,
        pts: &[[f64; 2]],
        p: [f64; 2],
        seeds: &[usize],
        constrained: &ConstrainedEdgeMap,
        split_edge: Option<[usize; 2]>,
    ) -> BTreeSet<usize> {
        let mut cavity: BTreeSet<usize> = BTreeSet::new();
        let mut queue: VecDeque<usize> = VecDeque::new();

        for &s in seeds {
            if cavity.insert(s) {
                queue.push_back(s);
            }
        }

        while let Some(tid) = queue.pop_front() {
            let tri = self.tris[tid];

            for slot in 0..3 {
                let [a, b] = tri_edge(tri.v, slot);
                let ce = canonical_edge(a, b);

                if constrained.contains_key(&ce) && Some(ce) != split_edge {
                    continue;
                }

                let Some(nb) = tri.n[slot] else {
                    continue;
                };

                if !self.tris[nb].alive || cavity.contains(&nb) {
                    continue;
                }

                // Never admit `nb` if it shares any other constrained edge with a triangle already
                // inside `cavity` (which would otherwise bury that constrained edge inside the
                // cavity).
                let nb_tri = self.tris[nb];
                let mut conflicts_constrained = false;

                for nb_slot in 0..3 {
                    let [na, nb_v] = tri_edge(nb_tri.v, nb_slot);
                    let nce = canonical_edge(na, nb_v);

                    if constrained.contains_key(&nce)
                        && Some(nce) != split_edge
                        && nb_tri.n[nb_slot].is_some_and(|opp| cavity.contains(&opp))
                    {
                        conflicts_constrained = true;
                        break;
                    }
                }

                if conflicts_constrained {
                    continue;
                }

                let [v0, v1, v2] = nb_tri.v;

                if incircle2d_exact(pts[v0], pts[v1], pts[v2], p) > 0.0 {
                    cavity.insert(nb);
                    queue.push_back(nb);
                }
            }
        }

        cavity
    }

    fn cavity_boundary_edges(
        &self,
        cavity: &BTreeSet<usize>,
        constrained: &ConstrainedEdgeMap,
        split_edge: Option<[usize; 2]>,
    ) -> Vec<([usize; 2], usize)> {
        let mut boundary: Vec<([usize; 2], usize)> = Vec::new();

        for &tid in cavity {
            let tri = self.tris[tid];

            for slot in 0..3 {
                let [a, b] = tri_edge(tri.v, slot);
                let ce = canonical_edge(a, b);
                let is_other_constrained = constrained.contains_key(&ce) && Some(ce) != split_edge;

                let is_boundary = match tri.n[slot] {
                    None => true,
                    Some(nb) => !cavity.contains(&nb) || is_other_constrained,
                };

                if is_boundary {
                    boundary.push(([a, b], tid));
                }
            }
        }

        boundary
    }

    fn keep_seed_component(
        &self,
        cavity: &mut BTreeSet<usize>,
        seed_set: &BTreeSet<usize>,
        constrained: &ConstrainedEdgeMap,
        split_edge: Option<[usize; 2]>,
    ) {
        let mut visited: BTreeSet<usize> = BTreeSet::new();
        let mut queue: VecDeque<usize> = VecDeque::new();

        for &s in seed_set {
            if cavity.contains(&s) && visited.insert(s) {
                queue.push_back(s);
            }
        }

        while let Some(tid) = queue.pop_front() {
            let tri = self.tris[tid];

            for slot in 0..3 {
                let [a, b] = tri_edge(tri.v, slot);
                let ce = canonical_edge(a, b);

                if constrained.contains_key(&ce) && Some(ce) != split_edge {
                    continue;
                }

                let Some(nb) = tri.n[slot] else {
                    continue;
                };

                if cavity.contains(&nb) && visited.insert(nb) {
                    queue.push_back(nb);
                }
            }
        }

        *cavity = visited;
    }

    /// Shrink `cavity` by dropping non-seed triangles until all four topological and geometric
    /// invariants hold:
    /// 1. Every cavity boundary edge (except `split_edge`) forms a strictly CCW (and optionally
    ///    non-degenerate) triangle with `p`.
    /// 2. No constrained edge other than `split_edge` has both sides inside `cavity`.
    /// 3. No vertex is swallowed strictly inside `cavity`.
    /// 4. The cavity boundary forms a single simple cycle (every boundary vertex has in-degree and
    ///    out-degree equal to `1`).
    pub(super) fn shrink_cavity_to_star(
        &self,
        query: &CavityQuery<'_>,
        seed_set: &BTreeSet<usize>,
        mut cavity: BTreeSet<usize>,
    ) -> Option<StarCavity> {
        let max_iters = cavity.len() + 1;

        for _ in 0..max_iters {
            let boundary = self.cavity_boundary_edges(&cavity, query.constrained, query.split_edge);

            if boundary.is_empty() {
                return None;
            }

            // 1. Star-shaped CCW visibility from `p`.
            let mut bad_tri: Option<usize> = None;

            for &([a, b], tid) in &boundary {
                if Some(canonical_edge(a, b)) == query.split_edge {
                    continue;
                }

                let ccw = orient2d_exact(query.pts[a], query.pts[b], query.p) > 0.0;
                let non_degen = !query.check_non_degen
                    || is_non_degenerate_tri_2d(query.pts[a], query.pts[b], query.p);

                if !ccw || !non_degen {
                    if !seed_set.contains(&tid) {
                        bad_tri = Some(tid);
                        break;
                    }

                    return None;
                }
            }

            if let Some(rm) = bad_tri {
                cavity.remove(&rm);
                self.keep_seed_component(
                    &mut cavity,
                    seed_set,
                    query.constrained,
                    query.split_edge,
                );
                continue;
            }

            // 2. Ensure no other constrained edge has both incident triangles inside `cavity`.
            let mut conflict_rm: Option<usize> = None;

            'conflict_check: for &tid in &cavity {
                let tri = self.tris[tid];

                for slot in 0..3 {
                    let [a, b] = tri_edge(tri.v, slot);
                    let ce = canonical_edge(a, b);

                    if query.constrained.contains_key(&ce)
                        && Some(ce) != query.split_edge
                        && let Some(nb) = tri.n[slot]
                        && cavity.contains(&nb)
                    {
                        if !seed_set.contains(&tid) {
                            conflict_rm = Some(tid);
                        } else if !seed_set.contains(&nb) {
                            conflict_rm = Some(nb);
                        } else {
                            return None;
                        }

                        break 'conflict_check;
                    }
                }
            }

            if let Some(rm) = conflict_rm {
                cavity.remove(&rm);
                self.keep_seed_component(
                    &mut cavity,
                    seed_set,
                    query.constrained,
                    query.split_edge,
                );
                continue;
            }

            // 3. Ensure no existing mesh vertex is swallowed inside `cavity`.
            let mut all_verts: BTreeSet<usize> = BTreeSet::new();
            let mut bnd_verts: BTreeSet<usize> = BTreeSet::new();

            for &tid in &cavity {
                for v in self.tris[tid].v {
                    all_verts.insert(v);
                }
            }

            for &([a, b], _) in &boundary {
                bnd_verts.insert(a);
                bnd_verts.insert(b);
            }

            let mut swallowed_rm: Option<usize> = None;

            for v in all_verts {
                if !bnd_verts.contains(&v) {
                    swallowed_rm = cavity
                        .iter()
                        .copied()
                        .find(|&tid| !seed_set.contains(&tid) && self.tris[tid].v.contains(&v));

                    swallowed_rm?;

                    break;
                }
            }

            if let Some(rm) = swallowed_rm {
                cavity.remove(&rm);
                self.keep_seed_component(
                    &mut cavity,
                    seed_set,
                    query.constrained,
                    query.split_edge,
                );
                continue;
            }

            // 4. Ensure the cavity boundary has no pinched vertices (`in_deg == out_deg == 1`).
            let mut out_deg: BTreeMap<usize, usize> = BTreeMap::new();
            let mut in_deg: BTreeMap<usize, usize> = BTreeMap::new();

            for &([a, b], _) in &boundary {
                *out_deg.entry(a).or_insert(0) += 1;
                *in_deg.entry(b).or_insert(0) += 1;
            }

            let mut pinch_rm: Option<usize> = None;

            for (&v, &od) in &out_deg {
                let id = in_deg.get(&v).copied().unwrap_or(0);

                if od != 1 || id != 1 {
                    pinch_rm = boundary.iter().find_map(|&([a, b], tid)| {
                        if (a == v || b == v) && !seed_set.contains(&tid) {
                            Some(tid)
                        } else {
                            None
                        }
                    });

                    pinch_rm?;

                    break;
                }
            }

            if let Some(rm) = pinch_rm {
                cavity.remove(&rm);
                self.keep_seed_component(
                    &mut cavity,
                    seed_set,
                    query.constrained,
                    query.split_edge,
                );
                continue;
            }

            return Some((cavity, boundary));
        }

        None
    }

    pub(super) fn insert_point_bowyer_watson(
        &mut self,
        pts: &[[f64; 2]],
        p_idx: usize,
        constrained: &ConstrainedEdgeMap,
        split_edge: Option<[usize; 2]>,
        check_non_degen: bool,
    ) -> bool {
        let p = pts[p_idx];

        let Some(seeds) = self.collect_seed_triangles(pts, p, constrained, split_edge) else {
            return false;
        };

        let seed_set: BTreeSet<usize> = seeds.iter().copied().collect();
        let raw_cavity = self.expand_cavity_bfs(pts, p, &seeds, constrained, split_edge);

        let query = CavityQuery {
            pts,
            p,
            constrained,
            split_edge,
            check_non_degen,
        };

        let Some((cavity, boundary)) = self.shrink_cavity_to_star(&query, &seed_set, raw_cavity)
        else {
            return false;
        };

        let mut new_tris: Vec<[usize; 3]> = Vec::with_capacity(boundary.len());

        for ([a, b], _) in boundary {
            if Some(canonical_edge(a, b)) == split_edge {
                continue;
            }

            new_tris.push([a, b, p_idx]);
        }

        if new_tris.is_empty() {
            return false;
        }

        let dead_tris: Vec<usize> = cavity.into_iter().collect();
        let _ = self.replace_cavity(&dead_tris, &new_tris);

        true
    }
}
