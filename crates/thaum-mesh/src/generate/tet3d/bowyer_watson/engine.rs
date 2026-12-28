//! Core 3D Bowyer–Watson incremental Delaunay tetrahedralization engine and mesh extraction.

use alloc::vec;
use alloc::vec::Vec;

use thaum::Float;
use thaum_geometry::Point3;

use crate::generate::predicates::{canonical_edge, orient3d_exact};
use crate::mesh::{BoundaryFace, BoundaryTag, Cell, Mesh, MeshError, RegionId, point_from_si};

use super::hilbert::{brio_hilbert3d_order, splitmix64};
use super::symbolic::SUPER_DIRS;

#[derive(Clone, Copy, Debug)]
pub(super) struct BwTet {
    /// Four positively oriented vertex indices (`orient3d_exact(v0, v1, v2, v3) > 0`).
    pub(super) v: [usize; 4],
    /// Adjacent alive tetrahedron across face `i` (the face opposite `v[i]`).
    pub(super) neighbors: [Option<usize>; 4],
    pub(super) alive: bool,
}

/// Four inward-oriented faces of positively oriented tetrahedron `[v0, v1, v2, v3]`.
///
/// Face `i` is opposite vertex `v[i]` and satisfies `orient3d_exact(f[0], f[1], f[2], v[i]) > 0`.
#[inline]
pub(super) const fn tet_inward_faces(v: [usize; 4]) -> [[usize; 3]; 4] {
    [
        [v[1], v[3], v[2]], // opposite v0
        [v[0], v[2], v[3]], // opposite v1
        [v[0], v[3], v[1]], // opposite v2
        [v[0], v[1], v[2]], // opposite v3
    ]
}

/// Four outward-oriented faces of positively oriented tetrahedron `[v0, v1, v2, v3]`.
///
/// Face `i` is opposite vertex `v[i]`, matching `BwTet::neighbors[i]`.
#[inline]
pub(in crate::generate::tet3d) const fn tet_outward_faces(v: [usize; 4]) -> [[usize; 3]; 4] {
    [
        [v[1], v[2], v[3]], // opposite v0
        [v[0], v[3], v[2]], // opposite v1
        [v[0], v[1], v[3]], // opposite v2
        [v[0], v[2], v[1]], // opposite v3
    ]
}

#[inline]
pub(in crate::generate::tet3d) fn sorted_face_key(f: [usize; 3]) -> [usize; 3] {
    let mut k = f;
    k.sort_unstable();
    k
}

#[inline]
pub(super) fn local_vertex_index(tv: [usize; 4], vid: usize) -> Option<usize> {
    if tv[0] == vid {
        Some(0)
    } else if tv[1] == vid {
        Some(1)
    } else if tv[2] == vid {
        Some(2)
    } else if tv[3] == vid {
        Some(3)
    } else {
        None
    }
}

#[inline]
pub(super) fn local_face_index(tv: [usize; 4], face: [usize; 3]) -> Option<usize> {
    let [a, b, c] = face;
    let mut opp = None;
    let mut matched = 0_usize;

    for (idx, &v) in tv.iter().enumerate() {
        if v == a || v == b || v == c {
            matched += 1;
        } else {
            opp = Some(idx);
        }
    }

    if matched == 3 { opp } else { None }
}

/// Boundary face of a Bowyer–Watson cavity paired with its optional external neighbor `(tet, local_face)`.
pub(super) type CavityBoundaryFace = ([usize; 3], Option<(usize, usize)>);

pub(super) struct BowyerWatson3D {
    pub(super) pts: Vec<[f64; 3]>,
    pub(super) super_start: usize,
    pub(super) super_center: [f64; 3],
    pub(super) tets: Vec<BwTet>,
    free_tets: Vec<usize>,
    /// One alive incident tetrahedron per vertex for `O(1)` local star lookup.
    pub(super) vertex_to_tet: Vec<Option<usize>>,
    /// Most recently created alive tetrahedron (starting hint for visibility walk).
    last_tet: Option<usize>,
    /// Deterministic PRNG state for stochastic remembering visibility walks.
    walk_rng: u64,
    /// Number of times point location had to fall back to a full linear scan (for diagnostics).
    pub(super) linear_fallbacks: usize,

    // Reusable per-insertion scratch buffers (zero steady-state heap allocations per point):
    cavity_stamp: Vec<u32>,
    current_stamp: u32,
    pub(super) visit_stamp: Vec<u32>,
    current_visit: u32,
    vertex_stamp: Vec<u32>,
    current_vstamp: u32,
    cavity_tets: Vec<usize>,
    pub(super) work_stack: Vec<usize>,
    boundary_faces: Vec<CavityBoundaryFace>,
    internal_faces: Vec<([usize; 2], usize, usize)>,
}

impl BowyerWatson3D {
    pub(super) fn new(input_pts: &[[f64; 3]]) -> Result<Self, MeshError> {
        if input_pts.len() < 4 {
            return Err(MeshError::EmptyMesh);
        }

        let mut min_c = input_pts[0];
        let mut max_c = input_pts[0];

        for &p in input_pts {
            if !p.iter().all(|c| c.is_finite()) {
                return Err(MeshError::NonFiniteCoordinate);
            }

            for k in 0..3 {
                min_c[k] = Float::min(min_c[k], p[k]);
                max_c[k] = Float::max(max_c[k], p[k]);
            }
        }

        let span = Float::max(
            max_c[0] - min_c[0],
            Float::max(max_c[1] - min_c[1], max_c[2] - min_c[2]),
        );

        if !span.is_finite() || span <= 0.0 {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        let cx = f64::midpoint(min_c[0], max_c[0]);
        let cy = f64::midpoint(min_c[1], max_c[1]);
        let cz = f64::midpoint(min_c[2], max_c[2]);
        let super_center = [cx, cy, cz];
        let s = 1024.0 * span;

        // Regular symmetric super-tetrahedron enclosing the entire bounding box strictly inside;
        // paired with exact `M -> +infinity` symbolic predicates so super-vertices can never
        // encroach on any convex hull circumsphere regardless of aspect ratio or point count.
        let s0 = [
            cx + s * SUPER_DIRS[0][0],
            cy + s * SUPER_DIRS[0][1],
            cz + s * SUPER_DIRS[0][2],
        ];
        let s1 = [
            cx + s * SUPER_DIRS[1][0],
            cy + s * SUPER_DIRS[1][1],
            cz + s * SUPER_DIRS[1][2],
        ];
        let s2 = [
            cx + s * SUPER_DIRS[2][0],
            cy + s * SUPER_DIRS[2][1],
            cz + s * SUPER_DIRS[2][2],
        ];
        let s3 = [
            cx + s * SUPER_DIRS[3][0],
            cy + s * SUPER_DIRS[3][1],
            cz + s * SUPER_DIRS[3][2],
        ];

        let total_pts = input_pts.len() + 4;
        let est_tets = input_pts.len().saturating_mul(7).max(32);

        // Preserve exact caller vertex index mapping: PLC/input vertex `i` always lives at `4 + i`,
        // while insertion order follows BRIO + 3D Hilbert spatial locality!
        let mut pts = Vec::with_capacity(total_pts);
        pts.push(s0);
        pts.push(s1);
        pts.push(s2);
        pts.push(s3);
        pts.extend_from_slice(input_pts);

        let mut bw = Self {
            pts,
            super_start: 0,
            super_center,
            tets: Vec::with_capacity(est_tets),
            free_tets: Vec::with_capacity(64),
            vertex_to_tet: vec![None; total_pts],
            last_tet: None,
            walk_rng: 0x9e37_79b9_7f4a_7c15_u64,
            linear_fallbacks: 0,
            cavity_stamp: Vec::with_capacity(est_tets),
            current_stamp: 0,
            visit_stamp: Vec::with_capacity(est_tets),
            current_visit: 0,
            vertex_stamp: vec![0; total_pts],
            current_vstamp: 0,
            cavity_tets: Vec::with_capacity(64),
            work_stack: Vec::with_capacity(64),
            boundary_faces: Vec::with_capacity(128),
            internal_faces: Vec::with_capacity(384),
        };

        let mut root_v = [0, 1, 2, 3];

        if orient3d_exact(
            bw.pts[root_v[0]],
            bw.pts[root_v[1]],
            bw.pts[root_v[2]],
            bw.pts[root_v[3]],
        ) < 0.0
        {
            root_v.swap(2, 3);
        }

        let _ = bw.alloc_tet(root_v, [None; 4]);

        let insertion_order = brio_hilbert3d_order(input_pts, min_c, max_c);

        for orig_idx in insertion_order {
            let vid = 4 + orig_idx;
            let _ = bw.insert_existing_vertex(vid)?;
        }

        Ok(bw)
    }

    #[inline]
    fn next_cavity_stamps(&mut self) -> (u32, u32) {
        if self.cavity_stamp.len() < self.tets.len() {
            self.cavity_stamp.resize(self.tets.len(), 0);
        }

        if self.current_stamp >= u32::MAX - 2 {
            self.cavity_stamp.fill(0);
            self.current_stamp = 2;
        } else {
            self.current_stamp += 2;
        }

        (self.current_stamp - 1, self.current_stamp)
    }

    #[inline]
    pub(super) fn next_visit_stamp(&mut self) -> u32 {
        if self.visit_stamp.len() < self.tets.len() {
            self.visit_stamp.resize(self.tets.len(), 0);
        }

        if self.current_visit == u32::MAX {
            self.visit_stamp.fill(0);
            self.current_visit = 1;
        } else {
            self.current_visit += 1;
        }

        self.current_visit
    }

    #[inline]
    fn next_vertex_stamp(&mut self) -> u32 {
        if self.vertex_stamp.len() < self.pts.len() {
            self.vertex_stamp.resize(self.pts.len(), 0);
        }

        if self.current_vstamp == u32::MAX {
            self.vertex_stamp.fill(0);
            self.current_vstamp = 1;
        } else {
            self.current_vstamp += 1;
        }

        self.current_vstamp
    }

    #[inline]
    pub(super) fn alloc_tet(&mut self, v: [usize; 4], neighbors: [Option<usize>; 4]) -> usize {
        debug_assert!(self.orient3d_tet(v) > 0.0);

        let tet = BwTet {
            v,
            neighbors,
            alive: true,
        };

        let tid = if let Some(slot) = self.free_tets.pop() {
            self.tets[slot] = tet;
            slot
        } else {
            let slot = self.tets.len();
            self.tets.push(tet);
            self.cavity_stamp.push(0);
            self.visit_stamp.push(0);
            slot
        };

        for vi in v {
            self.vertex_to_tet[vi] = Some(tid);
        }

        self.last_tet = Some(tid);

        tid
    }

    #[inline]
    pub(super) fn kill_tet(&mut self, tid: usize) {
        if !self.tets[tid].alive {
            return;
        }

        self.tets[tid].alive = false;
        self.tets[tid].neighbors = [None; 4];
        self.free_tets.push(tid);
    }

    #[inline]
    pub(super) fn find_back_face(&self, nb: usize, target: usize) -> Option<usize> {
        let nbs = self.tets[nb].neighbors;

        if nbs[0] == Some(target) {
            Some(0)
        } else if nbs[1] == Some(target) {
            Some(1)
        } else if nbs[2] == Some(target) {
            Some(2)
        } else if nbs[3] == Some(target) {
            Some(3)
        } else {
            None
        }
    }

    #[inline]
    fn tet_contains_point(&self, tid: usize, p: [f64; 3]) -> bool {
        let faces = tet_inward_faces(self.tets[tid].v);

        faces.iter().all(|&f| self.orient3d_face_point(f, p) >= 0.0)
    }

    /// Locate an alive tetrahedron containing `p` (including on its boundary faces/edges) via a
    /// remembering stochastic visibility walk starting from the most recently created tet.
    fn locate_containing_tet(&mut self, p: [f64; 3]) -> Option<usize> {
        let mut current = match self.last_tet {
            Some(tid) if self.tets[tid].alive => tid,
            _ => self.tets.iter().rposition(|t| t.alive)?,
        };

        let mut prev_tet: Option<usize> = None;
        let max_steps = self.tets.len().saturating_mul(4).max(256);

        for _ in 0..max_steps {
            let tet = self.tets[current];
            let faces = tet_inward_faces(tet.v);
            let start = (splitmix64(&mut self.walk_rng) & 3) as usize;
            let mut next: Option<usize> = None;

            for offset in 0..4 {
                let fi = (start + offset) & 3;
                let nb = tet.neighbors[fi];

                // Remembering walk: skip the face we just entered from (strictly positive side).
                if prev_tet.is_some() && nb == prev_tet {
                    continue;
                }

                let f = faces[fi];

                if self.orient3d_face_point(f, p) < 0.0
                    && let Some(target) = nb
                {
                    next = Some(target);
                    break;
                }
            }

            if let Some(nb) = next {
                prev_tet = Some(current);
                current = nb;
            } else if self.tet_contains_point(current, p) {
                self.last_tet = Some(current);
                return Some(current);
            } else {
                break;
            }
        }

        // Unreachable emergency fallback on valid triangulations.
        self.linear_fallbacks += 1;

        for (tid, tet) in self.tets.iter().enumerate() {
            if !tet.alive {
                continue;
            }

            if self.tet_contains_point(tid, p) {
                self.last_tet = Some(tid);
                return Some(tid);
            }
        }

        None
    }

    pub(super) fn insert_point(&mut self, p: [f64; 3]) -> Result<usize, MeshError> {
        let Some(seed) = self.locate_containing_tet(p) else {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        };

        for &existing in &self.tets[seed].v {
            if self.pts[existing] == p {
                return Ok(existing);
            }
        }

        let vid = self.pts.len();
        self.pts.push(p);
        self.vertex_to_tet.push(None);
        self.vertex_stamp.push(0);

        self.insert_vertex_with_seed(vid, seed)
    }

    fn insert_existing_vertex(&mut self, vid: usize) -> Result<usize, MeshError> {
        let p = self.pts[vid];

        let Some(seed) = self.locate_containing_tet(p) else {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        };

        for &existing in &self.tets[seed].v {
            if self.pts[existing] == p {
                return Ok(existing);
            }
        }

        self.insert_vertex_with_seed(vid, seed)
    }

    fn insert_vertex_with_seed(&mut self, vid: usize, seed: usize) -> Result<usize, MeshError> {
        let p = self.pts[vid];
        let (cav_stamp, pin_stamp) = self.next_cavity_stamps();

        self.cavity_tets.clear();
        self.work_stack.clear();

        // 1. Build the pinned core P(p): all tetrahedra containing `p` (1 tet if strictly inside,
        //    2 tets if on a face, or the complete edge star if on an edge). Every boundary face of
        //    P(p) is strictly visible from `p` (orient3d > 0).
        self.cavity_stamp[seed] = pin_stamp;
        self.cavity_tets.push(seed);
        self.work_stack.push(seed);

        while let Some(tid) = self.work_stack.pop() {
            let tv = self.tets[tid].v;
            let nbs = self.tets[tid].neighbors;
            let faces = tet_inward_faces(tv);

            for fi in 0..4 {
                let Some(nb) = nbs[fi] else {
                    continue;
                };

                if self.cavity_stamp[nb] >= cav_stamp {
                    continue;
                }

                let f = faces[fi];

                if self.orient3d_face_point(f, p) == 0.0 && self.tet_contains_point(nb, p) {
                    self.cavity_stamp[nb] = pin_stamp;
                    self.cavity_tets.push(nb);
                    self.work_stack.push(nb);
                }
            }
        }

        // 2. Flood-fill the Bowyer–Watson Delaunay cavity starting from the pinned core.
        self.work_stack.extend_from_slice(&self.cavity_tets);

        while let Some(tid) = self.work_stack.pop() {
            let nbs = self.tets[tid].neighbors;

            for nb in nbs.into_iter().flatten() {
                if self.cavity_stamp[nb] >= cav_stamp {
                    continue;
                }

                let nv = self.tets[nb].v;

                if self.insphere_tet_point(nv, p) {
                    self.cavity_stamp[nb] = cav_stamp;
                    self.cavity_tets.push(nb);
                    self.work_stack.push(nb);
                }
            }
        }

        // 3. Enforce strict star-shapedness (orient3d > 0 on every boundary face) and guard
        //    against swallowing any existing vertex after non-Delaunay boundary flips via pure
        //    monotone O(|C|) worklist shrinking.
        for &tid in &self.cavity_tets {
            if self.cavity_stamp[tid] == cav_stamp {
                self.work_stack.push(tid);
            }
        }

        loop {
            while let Some(tid) = self.work_stack.pop() {
                if self.cavity_stamp[tid] != cav_stamp {
                    continue;
                }

                let tv = self.tets[tid].v;
                let nbs = self.tets[tid].neighbors;
                let faces = tet_inward_faces(tv);
                let mut remove_tid = false;

                for fi in 0..4 {
                    if nbs[fi].is_some_and(|n| self.cavity_stamp[n] >= cav_stamp) {
                        continue;
                    }

                    let f = faces[fi];

                    if self.orient3d_face_point(f, p) <= 0.0 {
                        remove_tid = true;
                        break;
                    }
                }

                if remove_tid {
                    self.cavity_stamp[tid] = 0;

                    for nb in nbs.into_iter().flatten() {
                        if self.cavity_stamp[nb] == cav_stamp {
                            self.work_stack.push(nb);
                        }
                    }
                }
            }

            // 4. Extract finalized cavity boundary faces with their O(1) external neighbor links.
            self.boundary_faces.clear();
            let vstamp = self.next_vertex_stamp();

            for idx in 0..self.cavity_tets.len() {
                let tid = self.cavity_tets[idx];

                if self.cavity_stamp[tid] < cav_stamp {
                    continue;
                }

                let tv = self.tets[tid].v;
                let nbs = self.tets[tid].neighbors;
                let faces = tet_inward_faces(tv);

                for fi in 0..4 {
                    let nb = nbs[fi];

                    if nb.is_some_and(|n| self.cavity_stamp[n] >= cav_stamp) {
                        continue;
                    }

                    let f = faces[fi];
                    self.vertex_stamp[f[0]] = vstamp;
                    self.vertex_stamp[f[1]] = vstamp;
                    self.vertex_stamp[f[2]] = vstamp;

                    let ext = nb.map(|n| {
                        let back = self
                            .find_back_face(n, tid)
                            .expect("symmetric tet neighbor link missing");
                        (n, back)
                    });

                    self.boundary_faces.push((f, ext));
                }
            }

            // Verify no existing vertex became strictly enclosed inside the cavity (only possible
            // after non-Delaunay bistellar flips during boundary recovery).
            let mut swallowed_vertex: Option<usize> = None;

            'swallow_check: for &tid in &self.cavity_tets {
                if self.cavity_stamp[tid] < cav_stamp {
                    continue;
                }

                for vi in self.tets[tid].v {
                    if self.vertex_stamp[vi] != vstamp {
                        swallowed_vertex = Some(vi);
                        break 'swallow_check;
                    }
                }
            }

            let Some(swallowed) = swallowed_vertex else {
                break;
            };

            let mut shrunk_any = false;

            for idx in 0..self.cavity_tets.len() {
                let tid = self.cavity_tets[idx];

                if self.cavity_stamp[tid] == cav_stamp && self.tets[tid].v.contains(&swallowed) {
                    self.cavity_stamp[tid] = 0;
                    shrunk_any = true;

                    for nb in self.tets[tid].neighbors.into_iter().flatten() {
                        if self.cavity_stamp[nb] == cav_stamp {
                            self.work_stack.push(nb);
                        }
                    }
                }
            }

            if !shrunk_any {
                break;
            }
        }

        if self.boundary_faces.is_empty() {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        // 5. Kill all finalized cavity tets and replace them with star tets `[f0, f1, f2, vid]`,
        //    linking external neighbors in O(1) and internal star faces via sorted edge pairs.
        for idx in 0..self.cavity_tets.len() {
            let tid = self.cavity_tets[idx];

            if self.cavity_stamp[tid] >= cav_stamp {
                self.kill_tet(tid);
            }
        }

        self.internal_faces.clear();

        for bi in 0..self.boundary_faces.len() {
            let (f, ext) = self.boundary_faces[bi];
            let new_tid = self.alloc_tet(
                [f[0], f[1], f[2], vid],
                [None, None, None, ext.map(|(e, _)| e)],
            );

            if let Some((ext_tid, ext_face)) = ext {
                self.tets[ext_tid].neighbors[ext_face] = Some(new_tid);
            }

            // Internal star faces of `[f[0], f[1], f[2], vid]` containing `vid`:
            //   face 0 (opp f[0]): {f[1], f[2], vid}
            //   face 1 (opp f[1]): {f[0], f[2], vid}
            //   face 2 (opp f[2]): {f[0], f[1], vid}
            self.internal_faces
                .push((canonical_edge(f[1], f[2]), new_tid, 0));
            self.internal_faces
                .push((canonical_edge(f[0], f[2]), new_tid, 1));
            self.internal_faces
                .push((canonical_edge(f[0], f[1]), new_tid, 2));
        }

        self.internal_faces.sort_unstable_by_key(|&(e, _, _)| e);

        let mut i = 0_usize;

        while i + 1 < self.internal_faces.len() {
            let (e1, t1, f1) = self.internal_faces[i];
            let (e2, t2, f2) = self.internal_faces[i + 1];

            if e1 == e2 {
                self.tets[t1].neighbors[f1] = Some(t2);
                self.tets[t2].neighbors[f2] = Some(t1);
                i += 2;
            } else {
                i += 1;
            }
        }

        Ok(vid)
    }
}

/// Extract validated positively oriented tetrahedral `Mesh<F>` from `BowyerWatson3D` in `O(T)`
/// using direct per-tet neighbor pointers (zero global face maps).
pub(super) fn build_mesh_from_bw<F>(
    bw: &BowyerWatson3D,
    keep_tets: &[usize],
    region: RegionId,
    boundary_face_tags: Option<&[[Option<BoundaryTag>; 4]]>,
    default_boundary_tag: BoundaryTag,
) -> Result<Mesh<F>, MeshError> {
    if keep_tets.is_empty() {
        return Err(MeshError::EmptyMesh);
    }

    let mut kept = vec![false; bw.tets.len()];

    for &tid in keep_tets {
        kept[tid] = true;
    }

    let mut vert_remap: Vec<Option<usize>> = vec![None; bw.pts.len()];
    let mut vertices: Vec<Point3<F>> = Vec::new();
    let mut cells: Vec<Cell> = Vec::with_capacity(keep_tets.len());
    let mut boundary_faces: Vec<BoundaryFace> = Vec::new();

    for &tid in keep_tets {
        let raw = bw.tets[tid].v;

        debug_assert!(
            orient3d_exact(
                bw.pts[raw[0]],
                bw.pts[raw[1]],
                bw.pts[raw[2]],
                bw.pts[raw[3]],
            ) > 0.0
        );

        let mut mapped = [0_usize; 4];

        for (slot, old_v) in raw.into_iter().enumerate() {
            let new_v = if let Some(id) = vert_remap[old_v] {
                id
            } else {
                let id = vertices.len();
                vertices.push(point_from_si(bw.pts[old_v]));
                vert_remap[old_v] = Some(id);
                id
            };

            mapped[slot] = new_v;
        }

        cells.push(Cell::tetrahedron(mapped, region));

        let nbs = bw.tets[tid].neighbors;
        let out_faces = tet_outward_faces(mapped);

        for fi in 0..4 {
            if nbs[fi].is_none_or(|nb| !kept[nb]) {
                let tag = boundary_face_tags
                    .and_then(|tags| tags[tid][fi])
                    .unwrap_or(default_boundary_tag);

                boundary_faces.push(BoundaryFace::triangle(out_faces[fi], tag));
            }
        }
    }

    Mesh::new(vertices, cells, boundary_faces)
}
