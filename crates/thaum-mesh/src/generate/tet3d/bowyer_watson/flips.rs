//! Local vertex-star queries and 2-3 / 3-2 bistellar flips for 3D boundary recovery.

use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use crate::generate::predicates::canonical_edge;

use super::engine::{
    BowyerWatson3D, local_face_index, local_vertex_index, sorted_face_key, tet_inward_faces,
};

impl BowyerWatson3D {
    /// Return a valid alive tetrahedron incident to vertex `u` in `O(1)`.
    #[inline]
    fn vertex_seed_tet(&self, u: usize) -> Option<usize> {
        let tid = self.vertex_to_tet.get(u).copied().flatten()?;

        if self.tets[tid].alive && self.tets[tid].v.contains(&u) {
            Some(tid)
        } else {
            None
        }
    }

    /// Collect all alive tetrahedra in the local vertex star of `u` into `out` in `O(deg(u))`.
    fn collect_vertex_star(&mut self, u: usize, out: &mut Vec<usize>) {
        out.clear();

        let Some(start) = self.vertex_seed_tet(u) else {
            return;
        };

        let stamp = self.next_visit_stamp();
        self.work_stack.clear();

        self.visit_stamp[start] = stamp;
        self.work_stack.push(start);
        out.push(start);

        while let Some(tid) = self.work_stack.pop() {
            let tv = self.tets[tid].v;
            let nbs = self.tets[tid].neighbors;
            let Some(opp_u) = local_vertex_index(tv, u) else {
                continue;
            };

            // Cross the 3 faces incident to `u` (every face except `opp_u`).
            for (fi, &nb_opt) in nbs.iter().enumerate() {
                if fi == opp_u {
                    continue;
                }

                let Some(nb) = nb_opt else {
                    continue;
                };

                if self.visit_stamp[nb] != stamp && self.tets[nb].alive {
                    self.visit_stamp[nb] = stamp;
                    self.work_stack.push(nb);
                    out.push(nb);
                }
            }
        }
    }

    /// Check whether undirected edge `[u, v]` exists via `O(deg(u))` local vertex-star walk.
    pub(super) fn has_edge(&mut self, u: usize, v: usize) -> bool {
        let Some(start) = self.vertex_seed_tet(u) else {
            return false;
        };

        let stamp = self.next_visit_stamp();
        self.work_stack.clear();

        self.visit_stamp[start] = stamp;
        self.work_stack.push(start);

        while let Some(tid) = self.work_stack.pop() {
            let tv = self.tets[tid].v;

            if tv.contains(&v) {
                return true;
            }

            let Some(opp_u) = local_vertex_index(tv, u) else {
                continue;
            };

            let nbs = self.tets[tid].neighbors;

            for (fi, &nb_opt) in nbs.iter().enumerate() {
                if fi == opp_u {
                    continue;
                }

                let Some(nb) = nb_opt else {
                    continue;
                };

                if self.visit_stamp[nb] != stamp && self.tets[nb].alive {
                    self.visit_stamp[nb] = stamp;
                    self.work_stack.push(nb);
                }
            }
        }

        false
    }

    /// Locate an alive tetrahedron containing triangular `face` in `O(deg(face[0]))`, returning
    /// `(tid, local_face_index, neighbor_across_face)`.
    pub(super) fn find_face_tets(
        &mut self,
        face: [usize; 3],
    ) -> Option<(usize, usize, Option<usize>)> {
        let u = face[0];
        let start = self.vertex_seed_tet(u)?;
        let stamp = self.next_visit_stamp();

        self.work_stack.clear();
        self.visit_stamp[start] = stamp;
        self.work_stack.push(start);

        while let Some(tid) = self.work_stack.pop() {
            let tv = self.tets[tid].v;

            if let Some(fi) = local_face_index(tv, face) {
                return Some((tid, fi, self.tets[tid].neighbors[fi]));
            }

            let Some(opp_u) = local_vertex_index(tv, u) else {
                continue;
            };

            let nbs = self.tets[tid].neighbors;

            for (fi, &nb_opt) in nbs.iter().enumerate() {
                if fi == opp_u {
                    continue;
                }

                let Some(nb) = nb_opt else {
                    continue;
                };

                if self.visit_stamp[nb] != stamp && self.tets[nb].alive {
                    self.visit_stamp[nb] = stamp;
                    self.work_stack.push(nb);
                }
            }
        }

        None
    }

    pub(super) fn has_face(&mut self, f: [usize; 3]) -> bool {
        self.find_face_tets(f).is_some()
    }

    /// Attempt a single local `O(deg(u))` 2-3 bistellar flip to recover missing edge `[u, v]`
    /// without destroying any face in `protected_faces`.
    pub(super) fn try_recover_edge_23_flip(
        &mut self,
        u: usize,
        v: usize,
        protected_faces: &BTreeSet<[usize; 3]>,
    ) -> bool {
        let mut star = Vec::new();
        self.collect_vertex_star(u, &mut star);

        let mut candidate: Option<(usize, usize, [usize; 3])> = None;

        for tid in star {
            let tv = self.tets[tid].v;
            let Some(fu) = local_vertex_index(tv, u) else {
                continue;
            };
            let Some(t2) = self.tets[tid].neighbors[fu] else {
                continue;
            };

            if !self.tets[t2].alive || !self.tets[t2].v.contains(&v) {
                continue;
            }

            // Inward face of `tid` opposite `u` automatically satisfies `orient3d(f, u) > 0`.
            let f = tet_inward_faces(tv)[fu];

            if protected_faces.contains(&sorted_face_key(f)) {
                continue;
            }

            let new_tets = [[f[0], f[1], v, u], [f[1], f[2], v, u], [f[2], f[0], v, u]];

            let all_pos = new_tets.iter().all(|&nt| self.orient3d_tet(nt) > 0.0);

            if all_pos {
                candidate = Some((tid, t2, f));
                break;
            }
        }

        let Some((t1, t2, f)) = candidate else {
            return false;
        };

        // Record the 6 external neighbors of the bipyramid `{f0, f1, f2, u, v}` before killing.
        // For `t1` (vertices `{f0, f1, f2, u}`): `ext_t1[k]` is opposite `f[k]` in `t1`.
        // For `t2` (vertices `{f0, f1, f2, v}`): `ext_t2[k]` is opposite `f[k]` in `t2`.
        let mut ext_t1: [Option<(usize, usize)>; 3] = [None; 3];
        let mut ext_t2: [Option<(usize, usize)>; 3] = [None; 3];

        for k in 0..3 {
            let l1 = local_vertex_index(self.tets[t1].v, f[k]).expect("face vertex in t1");
            ext_t1[k] = self.tets[t1].neighbors[l1].map(|nb| {
                let back = self
                    .find_back_face(nb, t1)
                    .expect("symmetric neighbor on t1");
                (nb, back)
            });

            let l2 = local_vertex_index(self.tets[t2].v, f[k]).expect("face vertex in t2");
            ext_t2[k] = self.tets[t2].neighbors[l2].map(|nb| {
                let back = self
                    .find_back_face(nb, t2)
                    .expect("symmetric neighbor on t2");
                (nb, back)
            });
        }

        self.kill_tet(t1);
        self.kill_tet(t2);

        // Create the 3 new tets sharing new interior edge `[v, u]`:
        //   nt0 = [f0, f1, v, u]: opp v -> {f0,f1,u} = ext_t1[2], opp u -> {f0,f1,v} = ext_t2[2]
        //   nt1 = [f1, f2, v, u]: opp v -> {f1,f2,u} = ext_t1[0], opp u -> {f1,f2,v} = ext_t2[0]
        //   nt2 = [f2, f0, v, u]: opp v -> {f2,f0,u} = ext_t1[1], opp u -> {f2,f0,v} = ext_t2[1]
        let nt0 = self.alloc_tet(
            [f[0], f[1], v, u],
            [
                None,
                None,
                ext_t1[2].map(|(n, _)| n),
                ext_t2[2].map(|(n, _)| n),
            ],
        );
        let nt1 = self.alloc_tet(
            [f[1], f[2], v, u],
            [
                None,
                None,
                ext_t1[0].map(|(n, _)| n),
                ext_t2[0].map(|(n, _)| n),
            ],
        );
        let nt2 = self.alloc_tet(
            [f[2], f[0], v, u],
            [
                None,
                None,
                ext_t1[1].map(|(n, _)| n),
                ext_t2[1].map(|(n, _)| n),
            ],
        );

        // Internal cyclic links around `[v, u]`:
        //   nt0 opp f0 ({f1,v,u}) <-> nt1 opp f2 ({f1,v,u})
        //   nt1 opp f1 ({f2,v,u}) <-> nt2 opp f0 ({f2,v,u})
        //   nt2 opp f2 ({f0,v,u}) <-> nt0 opp f1 ({f0,v,u})
        self.tets[nt0].neighbors[0] = Some(nt1);
        self.tets[nt1].neighbors[1] = Some(nt0);

        self.tets[nt1].neighbors[0] = Some(nt2);
        self.tets[nt2].neighbors[1] = Some(nt1);

        self.tets[nt2].neighbors[0] = Some(nt0);
        self.tets[nt0].neighbors[1] = Some(nt2);

        // External back-links:
        if let Some((nb, bf)) = ext_t1[2] {
            self.tets[nb].neighbors[bf] = Some(nt0);
        }

        if let Some((nb, bf)) = ext_t2[2] {
            self.tets[nb].neighbors[bf] = Some(nt0);
        }

        if let Some((nb, bf)) = ext_t1[0] {
            self.tets[nb].neighbors[bf] = Some(nt1);
        }

        if let Some((nb, bf)) = ext_t2[0] {
            self.tets[nb].neighbors[bf] = Some(nt1);
        }

        if let Some((nb, bf)) = ext_t1[1] {
            self.tets[nb].neighbors[bf] = Some(nt2);
        }

        if let Some((nb, bf)) = ext_t2[1] {
            self.tets[nb].neighbors[bf] = Some(nt2);
        }

        true
    }

    /// Attempt a single local `O(deg(a))` 3-2 bistellar flip to recover missing triangular face
    /// `[a, b, c]` without destroying any edge in `protected_edges`.
    pub(super) fn try_recover_face_32_flip(
        &mut self,
        face: [usize; 3],
        protected_edges: &BTreeSet<[usize; 2]>,
    ) -> bool {
        let [a, b, c] = face;
        let mut star = Vec::new();
        self.collect_vertex_star(a, &mut star);

        let mut candidate: Option<(usize, usize, usize, usize, usize)> = None;

        for t_ab in star {
            let tv = self.tets[t_ab].v;

            if !tv.contains(&b) || tv.contains(&c) {
                continue;
            }

            let mut others = [0_usize; 2];
            let mut k = 0_usize;

            for &x in &tv {
                if x != a && x != b {
                    others[k] = x;
                    k += 1;
                }
            }

            if k != 2 {
                continue;
            }

            let [d, e] = others;

            if protected_edges.contains(&canonical_edge(d, e)) {
                continue;
            }

            // Walk the exact 3-cycle around edge `[d, e]`: `t_ab -> t_bc -> t_ca -> t_ab`.
            let Some(opp_a) = local_vertex_index(tv, a) else {
                continue;
            };
            let Some(t_bc) = self.tets[t_ab].neighbors[opp_a] else {
                continue;
            };

            if !self.tets[t_bc].alive {
                continue;
            }

            let tv_bc = self.tets[t_bc].v;

            if !(tv_bc.contains(&d)
                && tv_bc.contains(&e)
                && tv_bc.contains(&b)
                && tv_bc.contains(&c))
            {
                continue;
            }

            let Some(opp_b) = local_vertex_index(tv_bc, b) else {
                continue;
            };
            let Some(t_ca) = self.tets[t_bc].neighbors[opp_b] else {
                continue;
            };

            if !self.tets[t_ca].alive || t_ca == t_ab {
                continue;
            }

            let tv_ca = self.tets[t_ca].v;

            if !(tv_ca.contains(&d)
                && tv_ca.contains(&e)
                && tv_ca.contains(&c)
                && tv_ca.contains(&a))
            {
                continue;
            }

            let Some(opp_c) = local_vertex_index(tv_ca, c) else {
                continue;
            };

            if self.tets[t_ca].neighbors[opp_c] != Some(t_ab) {
                continue;
            }

            // Closed 3-cycle around `[d, e]` guarantees degree(d, e) == 3!
            let o_d = self.orient3d_tet([a, b, c, d]);
            let o_e = self.orient3d_tet([a, b, c, e]);

            if o_d * o_e < 0.0 {
                let (top, bot) = if o_d > 0.0 { (d, e) } else { (e, d) };
                candidate = Some((t_ab, t_bc, t_ca, top, bot));
                break;
            }
        }

        let Some((t_ab, t_bc, t_ca, top, bot)) = candidate else {
            return false;
        };

        // Record the 6 external neighbors of the 3-tet cluster before killing:
        //   nt_top = [a, b, c, top]:
        //     opp a ({b,c,top}) = t_bc opp bot
        //     opp b ({a,c,top}) = t_ca opp bot
        //     opp c ({a,b,top}) = t_ab opp bot
        //   nt_bot = [a, c, b, bot]:
        //     opp a ({c,b,bot}) = t_bc opp top
        //     opp c ({a,b,bot}) = t_ab opp top
        //     opp b ({a,c,bot}) = t_ca opp top
        let ext_of = |bw: &Self, tid: usize, opp_v: usize| -> Option<(usize, usize)> {
            let lf = local_vertex_index(bw.tets[tid].v, opp_v).expect("vertex in tet");
            bw.tets[tid].neighbors[lf].map(|nb| {
                let back = bw
                    .find_back_face(nb, tid)
                    .expect("symmetric neighbor in 3-2 flip");
                (nb, back)
            })
        };

        let ext_top_a = ext_of(self, t_bc, bot);
        let ext_top_b = ext_of(self, t_ca, bot);
        let ext_top_c = ext_of(self, t_ab, bot);

        let ext_bot_a = ext_of(self, t_bc, top);
        let ext_bot_c = ext_of(self, t_ab, top);
        let ext_bot_b = ext_of(self, t_ca, top);

        self.kill_tet(t_ab);
        self.kill_tet(t_bc);
        self.kill_tet(t_ca);

        let nt_top = self.alloc_tet(
            [a, b, c, top],
            [
                ext_top_a.map(|(n, _)| n),
                ext_top_b.map(|(n, _)| n),
                ext_top_c.map(|(n, _)| n),
                None,
            ],
        );
        let nt_bot = self.alloc_tet(
            [a, c, b, bot],
            [
                ext_bot_a.map(|(n, _)| n),
                ext_bot_c.map(|(n, _)| n),
                ext_bot_b.map(|(n, _)| n),
                Some(nt_top),
            ],
        );
        self.tets[nt_top].neighbors[3] = Some(nt_bot);

        if let Some((nb, bf)) = ext_top_a {
            self.tets[nb].neighbors[bf] = Some(nt_top);
        }

        if let Some((nb, bf)) = ext_top_b {
            self.tets[nb].neighbors[bf] = Some(nt_top);
        }

        if let Some((nb, bf)) = ext_top_c {
            self.tets[nb].neighbors[bf] = Some(nt_top);
        }

        if let Some((nb, bf)) = ext_bot_a {
            self.tets[nb].neighbors[bf] = Some(nt_bot);
        }

        if let Some((nb, bf)) = ext_bot_c {
            self.tets[nb].neighbors[bf] = Some(nt_bot);
        }

        if let Some((nb, bf)) = ext_bot_b {
            self.tets[nb].neighbors[bf] = Some(nt_bot);
        }

        true
    }
}
