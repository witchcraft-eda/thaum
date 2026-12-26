//! 3D Bowyer–Watson incremental Delaunay tetrahedralization engine, bistellar boundary recovery
//! flips, mesh extraction, and point-cloud / PLC tetrahedralization entry points.

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::vec;
use alloc::vec::Vec;

use thaum::{Coordinate, Float, Magnitude};
use thaum_geometry::Point3;

use super::exudation::exude_slivers_3d;
use super::plc::{
    SurfaceBvh3D, SurfacePlc3D, TetGenOptions, TetGenResult, point_inside_closed_surface,
};
use crate::extrude::check_watertight_surface;
use crate::generate::predicates::{
    canonical_edge, compute_tet_quality, dot_diff_exact, insphere3d_exact, orient3d_exact,
    orient3d_vec_exact, tet_quality_report,
};
use crate::generate::refine::{RefinementOptions, refine_tetrahedra_rivara};
use crate::mesh::{
    BoundaryFace, BoundaryTag, Cell, Mesh, MeshError, RegionId, cross3, dot3, point_from_si,
    point_si, sub3,
};

/// Symmetric regular super-tetrahedron vertex directions (all equal squared norm `||u_k||^2 = 3`,
/// positively oriented `det([u1-u0, u2-u0, u3-u0]) = +16 > 0`) for exact `M -> +infinity` symbolic
/// orientation and in-sphere predicates.
const SUPER_DIRS: [[f64; 3]; 4] = [
    [1.0, 1.0, 1.0],
    [1.0, -1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [-1.0, 1.0, -1.0],
];

// ---------------------------------------------------------------------------
// 3D Hilbert curve & BRIO spatial ordering (deterministic, no_std, no unsafe)
// ---------------------------------------------------------------------------

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);

    z ^ (z >> 31)
}

/// Compute a 63-bit 3D Hilbert space-filling curve index for 21-bit coordinates `(x, y, z)`
/// using Skilling's (2004) Gray-code inverse transform.
fn hilbert3d_key(x: u32, y: u32, z: u32) -> u64 {
    const BITS: u32 = 21;
    let mut coords = [x, y, z];

    let mut q = 1_u32 << (BITS - 1);

    while q > 1 {
        let p = q - 1;

        for i in 0..3 {
            if (coords[i] & q) != 0 {
                coords[0] ^= p;
            } else {
                let t = (coords[0] ^ coords[i]) & p;
                coords[0] ^= t;
                coords[i] ^= t;
            }
        }

        q >>= 1;
    }

    for i in 1..3 {
        coords[i] ^= coords[i - 1];
    }

    let mut t = 0_u32;
    let mut q = 1_u32 << (BITS - 1);

    while q > 1 {
        if (coords[2] & q) != 0 {
            t ^= q - 1;
        }

        q >>= 1;
    }

    for c in &mut coords {
        *c ^= t;
    }

    let mut key = 0_u64;

    for bit in (0..BITS).rev() {
        key = (key << 3)
            | ((((coords[0] >> bit) & 1) as u64) << 2)
            | ((((coords[1] >> bit) & 1) as u64) << 1)
            | (((coords[2] >> bit) & 1) as u64);
    }

    key
}

fn compute_hilbert_keys(pts: &[[f64; 3]], min_c: [f64; 3], max_c: [f64; 3]) -> Vec<u64> {
    const MAX_COORD: f64 = ((1_u32 << 21) - 1) as f64;

    let inv_ext = [
        if max_c[0] > min_c[0] {
            MAX_COORD / (max_c[0] - min_c[0])
        } else {
            0.0
        },
        if max_c[1] > min_c[1] {
            MAX_COORD / (max_c[1] - min_c[1])
        } else {
            0.0
        },
        if max_c[2] > min_c[2] {
            MAX_COORD / (max_c[2] - min_c[2])
        } else {
            0.0
        },
    ];

    pts.iter()
        .map(|&p| {
            let ix = Float::clamp((p[0] - min_c[0]) * inv_ext[0], 0.0, MAX_COORD) as u32;
            let iy = Float::clamp((p[1] - min_c[1]) * inv_ext[1], 0.0, MAX_COORD) as u32;
            let iz = Float::clamp((p[2] - min_c[2]) * inv_ext[2], 0.0, MAX_COORD) as u32;

            hilbert3d_key(ix, iy, iz)
        })
        .collect()
}

/// Deterministic Biased Randomized Insertion Order (BRIO, Amenta–Choi–Rote 2003) with per-round
/// 3D Hilbert curve sorting.
///
/// Guarantees `O(N log N)` expected Bowyer–Watson cavity work even on adversarial/cospherical
/// point sets while keeping consecutive insertions spatially adjacent for `O(1)` amortized
/// visibility walks.
fn brio_hilbert3d_order(pts: &[[f64; 3]], min_c: [f64; 3], max_c: [f64; 3]) -> Vec<usize> {
    const BASE_ROUND_SIZE: usize = 64;

    let n = pts.len();
    let keys = compute_hilbert_keys(pts, min_c, max_c);
    let mut order: Vec<usize> = (0..n).collect();

    if n <= BASE_ROUND_SIZE {
        order.sort_unstable_by_key(|&i| keys[i]);
        return order;
    }

    // Deterministic Fisher–Yates shuffle to partition points uniformly across BRIO rounds.
    let mut rng = 0x5448_4155_4d33_4442_u64 ^ (n as u64);

    for i in (1..n).rev() {
        let j = (splitmix64(&mut rng) as usize) % (i + 1);
        order.swap(i, j);
    }

    // Compute exponentially growing BRIO round boundaries by halving from `n` down to <= 64.
    let mut ends: Vec<usize> = Vec::new();
    let mut cur = n;

    while cur > BASE_ROUND_SIZE {
        ends.push(cur);
        cur /= 2;
    }

    ends.push(cur);
    ends.reverse();

    let mut start = 0_usize;

    for (round_idx, &end) in ends.iter().enumerate() {
        if round_idx.is_multiple_of(2) {
            order[start..end].sort_unstable_by_key(|&i| keys[i]);
        } else {
            order[start..end].sort_unstable_by_key(|&i| core::cmp::Reverse(keys[i]));
        }

        start = end;
    }

    order
}

// ---------------------------------------------------------------------------
// Internal 3D Bowyer–Watson incremental Delaunay tetrahedralization engine
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct BwTet {
    /// Four positively oriented vertex indices (`orient3d_exact(v0, v1, v2, v3) > 0`).
    v: [usize; 4],
    /// Adjacent alive tetrahedron across face `i` (the face opposite `v[i]`).
    neighbors: [Option<usize>; 4],
    alive: bool,
}

/// Four inward-oriented faces of positively oriented tetrahedron `[v0, v1, v2, v3]`.
///
/// Face `i` is opposite vertex `v[i]` and satisfies `orient3d_exact(f[0], f[1], f[2], v[i]) > 0`.
#[inline]
const fn tet_inward_faces(v: [usize; 4]) -> [[usize; 3]; 4] {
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
pub(super) const fn tet_outward_faces(v: [usize; 4]) -> [[usize; 3]; 4] {
    [
        [v[1], v[2], v[3]], // opposite v0
        [v[0], v[3], v[2]], // opposite v1
        [v[0], v[1], v[3]], // opposite v2
        [v[0], v[2], v[1]], // opposite v3
    ]
}

#[inline]
pub(super) fn sorted_face_key(f: [usize; 3]) -> [usize; 3] {
    let mut k = f;
    k.sort_unstable();
    k
}

#[inline]
fn local_vertex_index(tv: [usize; 4], vid: usize) -> Option<usize> {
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
fn local_face_index(tv: [usize; 4], face: [usize; 3]) -> Option<usize> {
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
type CavityBoundaryFace = ([usize; 3], Option<(usize, usize)>);

struct BowyerWatson3D {
    pts: Vec<[f64; 3]>,
    super_start: usize,
    super_center: [f64; 3],
    tets: Vec<BwTet>,
    free_tets: Vec<usize>,
    /// One alive incident tetrahedron per vertex for `O(1)` local star lookup.
    vertex_to_tet: Vec<Option<usize>>,
    /// Most recently created alive tetrahedron (starting hint for visibility walk).
    last_tet: Option<usize>,
    /// Deterministic PRNG state for stochastic remembering visibility walks.
    walk_rng: u64,
    /// Number of times point location had to fall back to a full linear scan (for diagnostics).
    linear_fallbacks: usize,

    // Reusable per-insertion scratch buffers (zero steady-state heap allocations per point):
    cavity_stamp: Vec<u32>,
    current_stamp: u32,
    visit_stamp: Vec<u32>,
    current_visit: u32,
    vertex_stamp: Vec<u32>,
    current_vstamp: u32,
    cavity_tets: Vec<usize>,
    work_stack: Vec<usize>,
    boundary_faces: Vec<CavityBoundaryFace>,
    internal_faces: Vec<([usize; 2], usize, usize)>,
}

impl BowyerWatson3D {
    fn new(input_pts: &[[f64; 3]]) -> Result<Self, MeshError> {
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
    fn is_super_vertex(&self, v: usize) -> bool {
        v >= self.super_start && v < self.super_start + 4
    }

    /// Exact `M -> +infinity` limit sign of `orient3d(f[0], f[1], f[2], p)` for finite point `p`.
    #[inline]
    fn orient3d_face_point(&self, f: [usize; 3], p: [f64; 3]) -> f64 {
        if f[0] >= 4 && f[1] >= 4 && f[2] >= 4 {
            return orient3d_exact(self.pts[f[0]], self.pts[f[1]], self.pts[f[2]], p);
        }

        self.orient3d_face_point_symbolic(f, p)
    }

    fn orient3d_face_point_symbolic(&self, f: [usize; 3], p: [f64; 3]) -> f64 {
        let mut v = f;
        let mut swaps = 0_usize;

        for i in 0..3 {
            for j in (i + 1)..3 {
                if self.is_super_vertex(v[i]) && !self.is_super_vertex(v[j]) {
                    v.swap(i, j);
                    swaps += 1;
                }
            }
        }

        let sign = if swaps.is_multiple_of(2) { 1.0 } else { -1.0 };
        let n_super = v.iter().filter(|&&x| self.is_super_vertex(x)).count();

        match n_super {
            0 => sign * orient3d_exact(self.pts[v[0]], self.pts[v[1]], self.pts[v[2]], p),
            1 => {
                // [a, b, s_k]: orient3d(a, b, c + M*u_k, p)
                //   = -M * det(b - a, p - a, u_k) + orient3d(a, b, c, p)
                let uk = SUPER_DIRS[v[2] - self.super_start];
                let m1 = -orient3d_vec_exact(self.pts[v[0]], self.pts[v[1]], p, uk);

                if m1 != 0.0 {
                    sign * m1
                } else {
                    sign * orient3d_exact(self.pts[v[0]], self.pts[v[1]], self.super_center, p)
                }
            }
            2 => {
                // [a, s_i, s_j]: orient3d(a, c + M*u_i, c + M*u_j, p)
                //   = M^2 * (p - a) . (u_i x u_j) + M * det(c - a, p - a, u_i - u_j)
                let ui = SUPER_DIRS[v[1] - self.super_start];
                let uj = SUPER_DIRS[v[2] - self.super_start];
                let m2 = dot_diff_exact(p, self.pts[v[0]], cross3(ui, uj));

                if m2 != 0.0 {
                    sign * m2
                } else {
                    sign * orient3d_vec_exact(self.pts[v[0]], self.super_center, p, sub3(ui, uj))
                }
            }
            _ => {
                // [s_i, s_j, s_k]: leading M^3 term is orient3d(u_i, u_j, u_k, 0).
                let ui = SUPER_DIRS[v[0] - self.super_start];
                let uj = SUPER_DIRS[v[1] - self.super_start];
                let uk = SUPER_DIRS[v[2] - self.super_start];

                sign * orient3d_exact(ui, uj, uk, [0.0; 3])
            }
        }
    }

    /// Exact `M -> +infinity` limit sign of `orient3d(v[0], v[1], v[2], v[3])`.
    #[inline]
    fn orient3d_tet(&self, v: [usize; 4]) -> f64 {
        if v[0] >= 4 && v[1] >= 4 && v[2] >= 4 && v[3] >= 4 {
            return orient3d_exact(
                self.pts[v[0]],
                self.pts[v[1]],
                self.pts[v[2]],
                self.pts[v[3]],
            );
        }

        if !self.is_super_vertex(v[3]) {
            return self.orient3d_face_point_symbolic([v[0], v[1], v[2]], self.pts[v[3]]);
        }

        self.orient3d_tet_symbolic(v)
    }

    fn orient3d_tet_symbolic(&self, tv: [usize; 4]) -> f64 {
        let mut v = tv;
        let mut swaps = 0_usize;

        for i in 0..4 {
            for j in (i + 1)..4 {
                if self.is_super_vertex(v[i]) && !self.is_super_vertex(v[j]) {
                    v.swap(i, j);
                    swaps += 1;
                }
            }
        }

        let sign = if swaps.is_multiple_of(2) { 1.0 } else { -1.0 };
        let n_super = v.iter().filter(|&&x| self.is_super_vertex(x)).count();

        match n_super {
            0 => {
                sign * orient3d_exact(
                    self.pts[v[0]],
                    self.pts[v[1]],
                    self.pts[v[2]],
                    self.pts[v[3]],
                )
            }
            1 => {
                // [a, b, c, s_k]: M * det(b-a, c-a, u_k) + orient3d(a, b, c, c_box)
                let uk = SUPER_DIRS[v[3] - self.super_start];
                let m1 = orient3d_vec_exact(self.pts[v[0]], self.pts[v[1]], self.pts[v[2]], uk);

                if m1 != 0.0 {
                    sign * m1
                } else {
                    sign * orient3d_exact(
                        self.pts[v[0]],
                        self.pts[v[1]],
                        self.pts[v[2]],
                        self.super_center,
                    )
                }
            }
            2 => {
                // [a, b, s_i, s_j]: M^2 * (b-a).(u_i x u_j) + M * det(c_box-a, b-a, u_i - u_j)
                let ui = SUPER_DIRS[v[2] - self.super_start];
                let uj = SUPER_DIRS[v[3] - self.super_start];
                let m2 = dot_diff_exact(self.pts[v[1]], self.pts[v[0]], cross3(ui, uj));

                if m2 != 0.0 {
                    sign * m2
                } else {
                    sign * orient3d_vec_exact(
                        self.pts[v[0]],
                        self.super_center,
                        self.pts[v[1]],
                        sub3(ui, uj),
                    )
                }
            }
            3 => {
                // [a, s_i, s_j, s_k]: M^3 * det(u_i, u_j, u_k) (non-zero +-4 for regular tet).
                let ui = SUPER_DIRS[v[1] - self.super_start];
                let uj = SUPER_DIRS[v[2] - self.super_start];
                let uk = SUPER_DIRS[v[3] - self.super_start];

                sign * orient3d_exact([0.0; 3], ui, uj, uk)
            }
            _ => {
                let ui = SUPER_DIRS[v[0] - self.super_start];
                let uj = SUPER_DIRS[v[1] - self.super_start];
                let uk = SUPER_DIRS[v[2] - self.super_start];
                let ul = SUPER_DIRS[v[3] - self.super_start];

                sign * orient3d_exact(ui, uj, uk, ul)
            }
        }
    }

    /// Exact `M -> +infinity` limit test for whether finite point `p` lies strictly inside the
    /// circumsphere of positively oriented tetrahedron `tv`.
    #[inline]
    fn insphere_tet_point(&self, tv: [usize; 4], p: [f64; 3]) -> bool {
        if tv[0] >= 4 && tv[1] >= 4 && tv[2] >= 4 && tv[3] >= 4 {
            return insphere3d_exact(
                self.pts[tv[0]],
                self.pts[tv[1]],
                self.pts[tv[2]],
                self.pts[tv[3]],
                p,
            ) > 0.0;
        }

        self.insphere_tet_point_symbolic(tv, p)
    }

    fn insphere_tet_point_symbolic(&self, tv: [usize; 4], p: [f64; 3]) -> bool {
        let mut v = tv;
        let mut swaps = 0_usize;

        for i in 0..4 {
            for j in (i + 1)..4 {
                if self.is_super_vertex(v[i]) && !self.is_super_vertex(v[j]) {
                    v.swap(i, j);
                    swaps += 1;
                }
            }
        }

        let n_super = v.iter().filter(|&&x| self.is_super_vertex(x)).count();

        match n_super {
            0 => {
                insphere3d_exact(
                    self.pts[tv[0]],
                    self.pts[tv[1]],
                    self.pts[tv[2]],
                    self.pts[tv[3]],
                    p,
                ) > 0.0
            }
            1 => {
                if swaps % 2 == 1 {
                    v.swap(0, 1);
                }

                // [a, b, c, s_k] positively oriented:
                //   leading M^2 term = +3 * orient3d(a, b, c, p).
                let c2 = orient3d_exact(self.pts[v[0]], self.pts[v[1]], self.pts[v[2]], p);

                if c2 != 0.0 {
                    c2 > 0.0
                } else {
                    // Coplanar hull face tie-break: finite super-vertex slices the plane in the
                    // exact 2D circumcircle of `(a, b, c)`, independent of M.
                    insphere3d_exact(
                        self.pts[tv[0]],
                        self.pts[tv[1]],
                        self.pts[tv[2]],
                        self.pts[tv[3]],
                        p,
                    ) > 0.0
                }
            }
            2 => {
                if swaps % 2 == 1 {
                    v.swap(0, 1);
                }

                // [a, b, s_i, s_j] positively oriented (equal norm ||u_i||^2 = ||u_j||^2 = 3):
                //   leading M^3 term = +3 * det(b - a, p - a, u_j - u_i).
                let ui = SUPER_DIRS[v[2] - self.super_start];
                let uj = SUPER_DIRS[v[3] - self.super_start];
                let c3 = orient3d_vec_exact(self.pts[v[0]], self.pts[v[1]], p, sub3(uj, ui));

                if c3 != 0.0 {
                    c3 > 0.0
                } else {
                    insphere3d_exact(
                        self.pts[tv[0]],
                        self.pts[tv[1]],
                        self.pts[tv[2]],
                        self.pts[tv[3]],
                        p,
                    ) > 0.0
                }
            }
            3 => {
                if swaps % 2 == 1 {
                    v.swap(2, 3);
                }

                // [a, s_i, s_j, s_k] positively oriented:
                //   leading M^4 term = +3 * (p - a) . ((u_j - u_i) x (u_k - u_i)).
                let ui = SUPER_DIRS[v[1] - self.super_start];
                let uj = SUPER_DIRS[v[2] - self.super_start];
                let uk = SUPER_DIRS[v[3] - self.super_start];
                let normal = cross3(sub3(uj, ui), sub3(uk, ui));
                let c4 = dot_diff_exact(p, self.pts[v[0]], normal);

                if c4 != 0.0 {
                    c4 > 0.0
                } else {
                    insphere3d_exact(
                        self.pts[tv[0]],
                        self.pts[tv[1]],
                        self.pts[tv[2]],
                        self.pts[tv[3]],
                        p,
                    ) > 0.0
                }
            }
            _ => true,
        }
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
    fn next_visit_stamp(&mut self) -> u32 {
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
    fn alloc_tet(&mut self, v: [usize; 4], neighbors: [Option<usize>; 4]) -> usize {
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
    fn kill_tet(&mut self, tid: usize) {
        if !self.tets[tid].alive {
            return;
        }

        self.tets[tid].alive = false;
        self.tets[tid].neighbors = [None; 4];
        self.free_tets.push(tid);
    }

    #[inline]
    fn find_back_face(&self, nb: usize, target: usize) -> Option<usize> {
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

    fn insert_point(&mut self, p: [f64; 3]) -> Result<usize, MeshError> {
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
    fn has_edge(&mut self, u: usize, v: usize) -> bool {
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
    fn find_face_tets(&mut self, face: [usize; 3]) -> Option<(usize, usize, Option<usize>)> {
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

    fn has_face(&mut self, f: [usize; 3]) -> bool {
        self.find_face_tets(f).is_some()
    }

    /// Attempt a single local `O(deg(u))` 2-3 bistellar flip to recover missing edge `[u, v]`
    /// without destroying any face in `protected_faces`.
    fn try_recover_edge_23_flip(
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
    fn try_recover_face_32_flip(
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

/// Extract validated positively oriented tetrahedral `Mesh<F>` from `BowyerWatson3D` in `O(T)`
/// using direct per-tet neighbor pointers (zero global face maps).
fn build_mesh_from_bw<F>(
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

// ---------------------------------------------------------------------------
// Boundary recovery face/edge tracker (O(log F) per split, worklist-driven)
// ---------------------------------------------------------------------------

struct RequiredSurfaceTracker {
    faces: Vec<Option<([usize; 3], BoundaryTag)>>,
    edge_to_faces: BTreeMap<[usize; 2], Vec<usize>>,
    active_edges: BTreeSet<[usize; 2]>,
    active_faces: BTreeSet<[usize; 3]>,
}

impl RequiredSurfaceTracker {
    fn new(initial: Vec<([usize; 3], BoundaryTag)>) -> Self {
        let mut tracker = Self {
            faces: Vec::with_capacity(initial.len() * 2),
            edge_to_faces: BTreeMap::new(),
            active_edges: BTreeSet::new(),
            active_faces: BTreeSet::new(),
        };

        for (f, tag) in initial {
            tracker.add_face(f, tag);
        }

        tracker
    }

    fn add_face(&mut self, f: [usize; 3], tag: BoundaryTag) -> usize {
        let idx = self.faces.len();
        self.faces.push(Some((f, tag)));
        self.active_faces.insert(sorted_face_key(f));

        for [u, v] in [[f[0], f[1]], [f[1], f[2]], [f[2], f[0]]] {
            let key = canonical_edge(u, v);
            self.edge_to_faces.entry(key).or_default().push(idx);
            self.active_edges.insert(key);
        }

        idx
    }

    fn remove_face(&mut self, idx: usize) {
        let Some((f, _)) = self.faces[idx].take() else {
            return;
        };

        self.active_faces.remove(&sorted_face_key(f));

        for [u, v] in [[f[0], f[1]], [f[1], f[2]], [f[2], f[0]]] {
            let key = canonical_edge(u, v);

            if let Some(list) = self.edge_to_faces.get_mut(&key) {
                list.retain(|&i| i != idx);

                if list.is_empty() {
                    self.edge_to_faces.remove(&key);
                    self.active_edges.remove(&key);
                }
            }
        }
    }

    /// Split all active required faces incident to edge `[u, v]` at Steiner vertex `mid`,
    /// returning `(new_edges, new_face_indices)` to enqueue onto the boundary recovery worklists.
    fn split_edge(&mut self, u: usize, v: usize, mid: usize) -> (Vec<[usize; 2]>, Vec<usize>) {
        let target = canonical_edge(u, v);
        let incident = self.edge_to_faces.get(&target).cloned().unwrap_or_default();

        let mut new_edges = Vec::with_capacity(incident.len() + 2);
        let mut new_faces = Vec::with_capacity(incident.len() * 2);

        new_edges.push(canonical_edge(u, mid));
        new_edges.push(canonical_edge(mid, v));

        for idx in incident {
            let Some((f, tag)) = self.faces[idx] else {
                continue;
            };

            self.remove_face(idx);

            let (f1, f2, opp) = if canonical_edge(f[0], f[1]) == target {
                ([f[0], mid, f[2]], [mid, f[1], f[2]], f[2])
            } else if canonical_edge(f[1], f[2]) == target {
                ([f[0], f[1], mid], [f[0], mid, f[2]], f[0])
            } else {
                ([f[0], f[1], mid], [mid, f[1], f[2]], f[1])
            };

            new_faces.push(self.add_face(f1, tag));
            new_faces.push(self.add_face(f2, tag));
            new_edges.push(canonical_edge(opp, mid));
        }

        (new_edges, new_faces)
    }

    fn active_face_list(&self) -> Vec<([usize; 3], BoundaryTag)> {
        self.faces.iter().filter_map(|&opt| opt).collect()
    }
}

// ---------------------------------------------------------------------------
// Public 3D Tetrahedralization API
// ---------------------------------------------------------------------------

/// Build a conforming, positively oriented 3D Delaunay tetrahedralization of an arbitrary 3D
/// point cloud using exact-predicate Bowyer–Watson insertion.
///
/// The resulting tetrahedral mesh covers the convex hull of `points` with zero inverted elements.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::EmptyMesh`] if fewer than 4 points are provided,
/// - [`MeshError::NonFiniteCoordinate`] if any point is non-finite,
/// - [`MeshError::DegenerateCell`] if all points are coplanar or fail to span a positive 3D
///   volume.
pub fn tetrahedralize_point_cloud_3d<F>(
    points: &[Point3<F>],
    region: RegionId,
    boundary_tag: BoundaryTag,
) -> Result<TetGenResult<F>, MeshError> {
    if points.len() < 4 {
        return Err(MeshError::EmptyMesh);
    }

    let pts: Vec<[f64; 3]> = points.iter().map(|&p| point_si(p)).collect();
    let bw = BowyerWatson3D::new(&pts)?;

    let mut keep_tets = Vec::with_capacity(bw.tets.len());

    for (tid, tet) in bw.tets.iter().enumerate() {
        if !tet.alive {
            continue;
        }

        if tet.v.iter().any(|&v| bw.is_super_vertex(v)) {
            continue;
        }

        if compute_tet_quality(
            bw.pts[tet.v[0]],
            bw.pts[tet.v[1]],
            bw.pts[tet.v[2]],
            bw.pts[tet.v[3]],
        )
        .is_some()
        {
            keep_tets.push(tid);
        }
    }

    let mesh = build_mesh_from_bw(&bw, &keep_tets, region, None, boundary_tag)?;
    let quality = tet_quality_report(&mesh)?;
    let boundary_report = check_watertight_surface(&mesh)?;

    Ok(TetGenResult {
        mesh,
        quality,
        boundary_report,
        slivers_removed: 0,
    })
}

/// Generate a conforming 3D tetrahedral [`Mesh`] bounded by a closed triangular [`SurfacePlc3D`]
/// using exact-predicate 3D Bowyer–Watson tetrahedralization, bistellar-flip + Steiner boundary
/// recovery, optional Rivara h-adaptive sizing refinement, and volume-preserving sliver exudation.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::InvalidGridDimensions`] or [`MeshError::NonPositiveSpacing`] if `options` are
///   invalid,
/// - [`MeshError::DegenerateCell`] if boundary recovery exhausts `max_steiner_points` or cannot
///   produce a positive-volume interior mesh.
pub fn tetrahedralize_surface_plc_3d<F>(
    plc: &SurfacePlc3D<F>,
    options: &TetGenOptions,
) -> Result<TetGenResult<F>, MeshError> {
    options.validate()?;

    let base_pts: Vec<[f64; 3]> = plc.vertices().iter().map(|&p| point_si(p)).collect();
    let mut bw = BowyerWatson3D::new(&base_pts)?;

    // Because BowyerWatson3D reserves indices `0..4` for the super-tetrahedron and preserves
    // caller vertex order, PLC vertex `i` always lives at index `4 + i`.
    let offset = 4_usize;
    let initial_faces: Vec<([usize; 3], BoundaryTag)> = plc
        .faces()
        .iter()
        .zip(plc.face_tags().iter())
        .map(|(&[a, b, c], &tag)| ([a + offset, b + offset, c + offset], tag))
        .collect();

    // Optional interior Steiner lattice seeding strictly inside the PLC, accelerated via BVH.
    if let Some(spacing_len) = options.interior_grid_spacing {
        let spacing = spacing_len.into_si();
        let mut min_c = base_pts[0];
        let mut max_c = base_pts[0];

        for &p in &base_pts[1..] {
            for k in 0..3 {
                min_c[k] = Float::min(min_c[k], p[k]);
                max_c[k] = Float::max(max_c[k], p[k]);
            }
        }

        let bvh = SurfaceBvh3D::build(&bw.pts, &initial_faces);
        let clearance = 0.35 * spacing;
        let nx = Float::floor((max_c[0] - min_c[0]) / spacing) as usize;
        let ny = Float::floor((max_c[1] - min_c[1]) / spacing) as usize;
        let nz = Float::floor((max_c[2] - min_c[2]) / spacing) as usize;

        let mut seeds: Vec<[f64; 3]> = Vec::new();

        for iz in 1..nz {
            let z = min_c[2] + (iz as f64) * spacing;

            for iy in 1..ny {
                let y = min_c[1] + (iy as f64) * spacing;

                for ix in 1..nx {
                    let x = min_c[0] + (ix as f64) * spacing;
                    let candidate = [x, y, z];

                    if !bvh.has_triangle_within_distance(candidate, clearance)
                        && bvh.point_inside(candidate)
                    {
                        seeds.push(candidate);
                    }
                }
            }
        }

        if !seeds.is_empty() {
            let order = brio_hilbert3d_order(&seeds, min_c, max_c);

            for idx in order {
                let _ = bw.insert_point(seeds[idx])?;
            }
        }
    }

    // Worklist-driven boundary recovery: recover missing boundary edges first (local 2-3 flips +
    // midpoint splits), then missing boundary faces (local 3-2 flips + longest-edge splits).
    let mut tracker = RequiredSurfaceTracker::new(initial_faces);
    let mut edge_queue: VecDeque<[usize; 2]> = VecDeque::new();
    let mut face_queue: VecDeque<usize> = VecDeque::new();

    for &edge in &tracker.active_edges {
        if !bw.has_edge(edge[0], edge[1]) {
            edge_queue.push_back(edge);
        }
    }

    for (idx, opt) in tracker.faces.iter().enumerate() {
        if let Some((f, _)) = *opt
            && !bw.has_face(f)
        {
            face_queue.push_back(idx);
        }
    }

    let mut steiner_used = 0_usize;

    loop {
        // 1. Drain missing boundary edges.
        if let Some([u, v]) = edge_queue.pop_front() {
            let key = canonical_edge(u, v);

            if !tracker.active_edges.contains(&key) || bw.has_edge(u, v) {
                continue;
            }

            if bw.try_recover_edge_23_flip(u, v, &tracker.active_faces) {
                continue;
            }

            if steiner_used >= options.max_steiner_points {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            let mid = [
                f64::midpoint(bw.pts[u][0], bw.pts[v][0]),
                f64::midpoint(bw.pts[u][1], bw.pts[v][1]),
                f64::midpoint(bw.pts[u][2], bw.pts[v][2]),
            ];
            let mid_id = bw.insert_point(mid)?;
            steiner_used += 1;

            let (new_edges, new_faces) = tracker.split_edge(u, v, mid_id);

            for e in new_edges {
                edge_queue.push_back(e);
            }

            for fi in new_faces {
                face_queue.push_back(fi);
            }

            continue;
        }

        // 2. Drain missing boundary faces.
        if let Some(face_idx) = face_queue.pop_front() {
            let Some((f, _)) = tracker.faces[face_idx] else {
                continue;
            };

            if bw.has_face(f) {
                continue;
            }

            // Ensure all 3 boundary edges of `f` exist before attempting a 3-2 face flip.
            let mut missing_sub_edge = false;

            for [u, v] in [[f[0], f[1]], [f[1], f[2]], [f[2], f[0]]] {
                if !bw.has_edge(u, v) {
                    edge_queue.push_back(canonical_edge(u, v));
                    missing_sub_edge = true;
                }
            }

            if missing_sub_edge {
                face_queue.push_back(face_idx);
                continue;
            }

            if bw.try_recover_face_32_flip(f, &tracker.active_edges) {
                continue;
            }

            if steiner_used >= options.max_steiner_points {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            // Split the longest edge of the missing boundary triangle so both adjacent surface
            // triangles remain strictly conforming.
            let candidates = [[f[0], f[1]], [f[1], f[2]], [f[2], f[0]]];
            let mut best = candidates[0];
            let mut best_len_sq = -1.0_f64;

            for [u, v] in candidates {
                let d = sub3(bw.pts[v], bw.pts[u]);
                let l2 = dot3(d, d);

                if l2 > best_len_sq {
                    best_len_sq = l2;
                    best = [u, v];
                }
            }

            let [u, v] = best;
            let mid = [
                f64::midpoint(bw.pts[u][0], bw.pts[v][0]),
                f64::midpoint(bw.pts[u][1], bw.pts[v][1]),
                f64::midpoint(bw.pts[u][2], bw.pts[v][2]),
            ];
            let mid_id = bw.insert_point(mid)?;
            steiner_used += 1;

            let (new_edges, new_faces) = tracker.split_edge(u, v, mid_id);

            for e in new_edges {
                edge_queue.push_back(e);
            }

            for fi in new_faces {
                face_queue.push_back(fi);
            }

            continue;
        }

        // 3. Verification sweep: confirm no previously recovered edge or face was encroached by
        //    later Steiner insertions.
        for &edge in &tracker.active_edges {
            if !bw.has_edge(edge[0], edge[1]) {
                edge_queue.push_back(edge);
            }
        }

        for (idx, opt) in tracker.faces.iter().enumerate() {
            if let Some((f, _)) = *opt
                && !bw.has_face(f)
            {
                face_queue.push_back(idx);
            }
        }

        if edge_queue.is_empty() && face_queue.is_empty() {
            break;
        }
    }

    // Mark recovered PLC boundary half-faces directly on incident tetrahedra in O(F * deg), then
    // classify interior vs. exterior tetrahedra via O(T) BFS parity flood-fill from exterior
    // super-tetrahedron-incident cells.
    let mut boundary_face_tags: Vec<[Option<BoundaryTag>; 4]> = vec![[None; 4]; bw.tets.len()];
    let mut all_faces_marked = true;

    for opt in &tracker.faces {
        let Some((f, tag)) = *opt else {
            continue;
        };

        if let Some((t1, f1, nb_opt)) = bw.find_face_tets(f) {
            boundary_face_tags[t1][f1] = Some(tag);

            if let Some(t2) = nb_opt
                && let Some(f2) = bw.find_back_face(t2, t1)
            {
                boundary_face_tags[t2][f2] = Some(tag);
            }
        } else {
            all_faces_marked = false;
        }
    }

    // State: 0 = unvisited, 1 = exterior, 2 = interior.
    let mut state: Vec<u8> = vec![0; bw.tets.len()];
    let mut bfs_queue: VecDeque<usize> = VecDeque::new();

    if all_faces_marked {
        for (tid, tet) in bw.tets.iter().enumerate() {
            if !tet.alive {
                continue;
            }

            if tet.v.iter().any(|&v| bw.is_super_vertex(v)) {
                state[tid] = 1;
                bfs_queue.push_back(tid);
            }
        }

        while let Some(tid) = bfs_queue.pop_front() {
            let cur_state = state[tid];
            let nbs = bw.tets[tid].neighbors;
            let btags = boundary_face_tags[tid];

            for fi in 0..4 {
                let Some(nb) = nbs[fi] else {
                    continue;
                };

                if !bw.tets[nb].alive {
                    continue;
                }

                let next_state = if btags[fi].is_some() {
                    if cur_state == 1 { 2 } else { 1 }
                } else {
                    cur_state
                };

                if state[nb] == 0 {
                    state[nb] = next_state;
                    bfs_queue.push_back(nb);
                } else {
                    debug_assert_eq!(
                        state[nb], next_state,
                        "BFS parity conflict across closed PLC surface"
                    );
                }
            }
        }
    }

    let mut fallback_faces: Option<Vec<([usize; 3], BoundaryTag)>> = None;
    let mut keep_tets = Vec::new();

    for (tid, tet) in bw.tets.iter().enumerate() {
        if !tet.alive {
            continue;
        }

        if tet.v.iter().any(|&v| bw.is_super_vertex(v)) {
            continue;
        }

        let is_inside = match state[tid] {
            2 => true,
            1 => false,
            _ => {
                // Clean fallback to exact solid-angle winding if any tet remained unclassified.
                let faces = fallback_faces.get_or_insert_with(|| tracker.active_face_list());
                let p0 = bw.pts[tet.v[0]];
                let p1 = bw.pts[tet.v[1]];
                let p2 = bw.pts[tet.v[2]];
                let p3 = bw.pts[tet.v[3]];
                let centroid = [
                    0.25 * (p0[0] + p1[0] + p2[0] + p3[0]),
                    0.25 * (p0[1] + p1[1] + p2[1] + p3[1]),
                    0.25 * (p0[2] + p1[2] + p2[2] + p3[2]),
                ];

                point_inside_closed_surface(centroid, &bw.pts, faces)
            }
        };

        if is_inside {
            keep_tets.push(tid);
        }
    }

    let mut mesh = build_mesh_from_bw(
        &bw,
        &keep_tets,
        options.region,
        Some(&boundary_face_tags),
        options.boundary_tag,
    )?;

    // Optional h-adaptive sizing refinement via 3D Rivara longest-edge bisection.
    if options.max_edge_length.is_some() || options.max_cell_volume.is_some() {
        let max_e = options.max_edge_length.map(Coordinate::into_si);
        let max_v = options.max_cell_volume.map(Coordinate::into_si);
        let refine_opts = RefinementOptions::new().with_max_iterations(12);

        let (refined, _) = refine_tetrahedra_rivara(&mesh, &refine_opts, |_, _, q| {
            let over_edge = max_e.is_some_and(|lim| q.max_edge.into_si() > lim);
            let over_vol = max_v.is_some_and(|lim| Magnitude::abs(q.signed_volume.into_si()) > lim);

            over_edge || over_vol
        })?;

        mesh = refined;
    }

    // Sliver exudation & quality optimization.
    let (mesh, slivers_removed) =
        if options.sliver_exudation_passes > 0 && options.min_dihedral_deg > 0.0 {
            exude_slivers_3d(
                &mesh,
                options.min_dihedral_deg,
                options.sliver_exudation_passes,
            )?
        } else {
            (mesh, 0)
        };

    let quality = tet_quality_report(&mesh)?;
    let boundary_report = check_watertight_surface(&mesh)?;

    Ok(TetGenResult {
        mesh,
        quality,
        boundary_report,
        slivers_removed,
    })
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::{
        BowyerWatson3D, brio_hilbert3d_order, hilbert3d_key, sorted_face_key, splitmix64,
        tet_inward_faces,
    };
    use crate::generate::predicates::orient3d_exact;

    fn assert_bw_topology_invariants(bw: &BowyerWatson3D) {
        let mut alive_count = 0_usize;

        for (tid, tet) in bw.tets.iter().enumerate() {
            if !tet.alive {
                continue;
            }

            alive_count += 1;

            assert!(
                bw.orient3d_tet(tet.v) > 0.0,
                "alive tet {tid} is inverted or degenerate"
            );

            let faces = tet_inward_faces(tet.v);

            for fi in 0..4 {
                if let Some(nb) = tet.neighbors[fi] {
                    assert!(
                        bw.tets[nb].alive,
                        "tet {tid} face {fi} links to dead tet {nb}"
                    );
                    let back = bw
                        .find_back_face(nb, tid)
                        .expect("neighbor link must be symmetric");
                    let nb_face = tet_inward_faces(bw.tets[nb].v)[back];

                    assert_eq!(
                        sorted_face_key(faces[fi]),
                        sorted_face_key(nb_face),
                        "shared face vertices mismatch between tet {tid} and tet {nb}"
                    );
                } else {
                    assert!(
                        faces[fi].iter().all(|&v| bw.is_super_vertex(v)),
                        "None neighbor on non-super-boundary face of tet {tid}"
                    );
                }
            }
        }

        assert!(alive_count > 0);

        // Verify vertex_to_tet invariants for all active non-duplicate vertices.
        for (vid, &opt) in bw.vertex_to_tet.iter().enumerate() {
            if let Some(tid) = opt {
                assert!(
                    bw.tets[tid].alive,
                    "vertex_to_tet[{vid}] points to dead tet"
                );
                assert!(
                    bw.tets[tid].v.contains(&vid),
                    "vertex_to_tet[{vid}] does not contain vertex {vid}"
                );
            }
        }
    }

    #[test]
    fn hilbert3d_key_visits_8x8x8_cube_with_unit_manhattan_steps() {
        let mut pts: Vec<(u64, [i32; 3])> = Vec::with_capacity(512);

        for z in 0..8_u32 {
            for y in 0..8_u32 {
                for x in 0..8_u32 {
                    pts.push((hilbert3d_key(x, y, z), [x as i32, y as i32, z as i32]));
                }
            }
        }

        pts.sort_unstable_by_key(|&(k, _)| k);

        for w in pts.windows(2) {
            let a = w[0].1;
            let b = w[1].1;
            let manhattan = (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs();

            assert_eq!(
                manhattan, 1,
                "3D Hilbert curve must step by unit distance, got {a:?} -> {b:?}"
            );
        }
    }

    #[test]
    fn brio_hilbert3d_order_is_valid_permutation() {
        let mut pts = Vec::with_capacity(500);
        let mut rng = 42_u64;

        for _ in 0..500 {
            let x = (splitmix64(&mut rng) % 10_000) as f64 * 1e-4;
            let y = (splitmix64(&mut rng) % 10_000) as f64 * 1e-4;
            let z = (splitmix64(&mut rng) % 10_000) as f64 * 1e-4;
            pts.push([x, y, z]);
        }

        let order = brio_hilbert3d_order(&pts, [0.0; 3], [1.0; 3]);
        let mut sorted = order.clone();
        sorted.sort_unstable();

        assert_eq!(sorted, (0..500).collect::<Vec<_>>());
    }

    #[test]
    fn bowyer_watson_3d_invariants_hold_on_random_and_cospherical_grids_with_zero_fallbacks() {
        // 1. 4x4x4 regular cospherical cube lattice (64 points, many exact cospherical octuplets).
        let mut grid_pts = Vec::with_capacity(64);

        for iz in 0..4 {
            for iy in 0..4 {
                for ix in 0..4 {
                    grid_pts.push([ix as f64, iy as f64, iz as f64]);
                }
            }
        }

        let bw_grid = BowyerWatson3D::new(&grid_pts).unwrap();

        assert_bw_topology_invariants(&bw_grid);
        assert_eq!(bw_grid.linear_fallbacks, 0);

        // 2. 500 random 3D points (including duplicate point rejection check).
        let mut rng = 0xdead_beef_cafe_babe_u64;
        let mut rand_pts = Vec::with_capacity(502);

        for _ in 0..500 {
            let x = ((splitmix64(&mut rng) >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
            let y = ((splitmix64(&mut rng) >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
            let z = ((splitmix64(&mut rng) >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
            rand_pts.push([x, y, z]);
        }

        rand_pts.push(rand_pts[17]);
        rand_pts.push(rand_pts[123]);

        let bw_rand = BowyerWatson3D::new(&rand_pts).unwrap();

        assert_bw_topology_invariants(&bw_rand);
        assert_eq!(bw_rand.linear_fallbacks, 0);
    }

    #[test]
    fn bistellar_23_and_32_flips_preserve_symmetric_neighbor_topology() {
        // 5-vertex convex triangular bipyramid: equatorial triangle (0, 1, 2) + poles (3, 4).
        // With poles far from equator, Delaunay initially splits into 2 tets sharing equatorial
        // face [0, 1, 2]; a 2-3 flip recovers pole-to-pole edge [3, 4] (creating 3 tets), and a
        // subsequent 3-2 flip recovers equatorial face [0, 1, 2] back (2 tets)!
        let pts = [
            [1.0, 0.0, 0.0],
            [-0.5, 0.866_025_403_784_438_6, 0.0],
            [-0.5, -0.866_025_403_784_438_6, 0.0],
            [0.0, 0.0, 2.5],
            [0.0, 0.0, -2.5],
        ];

        let mut bw = BowyerWatson3D::new(&pts).unwrap();
        let empty_faces = alloc::collections::BTreeSet::new();
        let empty_edges = alloc::collections::BTreeSet::new();

        assert_bw_topology_invariants(&bw);
        assert!(bw.has_face([4, 5, 6]));
        assert!(!bw.has_edge(7, 8));

        assert!(bw.try_recover_edge_23_flip(7, 8, &empty_faces));
        assert_bw_topology_invariants(&bw);
        assert!(bw.has_edge(7, 8));
        assert!(!bw.has_face([4, 5, 6]));

        assert!(bw.try_recover_face_32_flip([4, 5, 6], &empty_edges));
        assert_bw_topology_invariants(&bw);
        assert!(bw.has_face([4, 5, 6]));
        assert!(!bw.has_edge(7, 8));
    }

    #[test]
    fn symbolic_infinity_super_tet_predicates_match_large_m_exact_limit() {
        use super::SUPER_DIRS;
        use crate::generate::predicates::insphere3d_exact;

        let base_pts = [
            [0.0, 0.0, 0.0],
            [2.0, 0.3, -0.1],
            [-0.4, 2.5, 0.2],
            [0.7, -0.8, 3.1],
            [1.1, 1.3, 1.2],
        ];
        let bw = BowyerWatson3D::new(&base_pts).unwrap();

        let big_m = 1e6_f64;
        let big_pt = |vid: usize| -> [f64; 3] {
            if bw.is_super_vertex(vid) {
                let d = SUPER_DIRS[vid - bw.super_start];
                [
                    bw.super_center[0] + big_m * d[0],
                    bw.super_center[1] + big_m * d[1],
                    bw.super_center[2] + big_m * d[2],
                ]
            } else {
                bw.pts[vid]
            }
        };

        let sign = |v: f64| -> i8 {
            if v > 0.0 {
                1
            } else if v < 0.0 {
                -1
            } else {
                0
            }
        };

        let query = [0.6, 0.4, 0.9];

        // Test all 4-combinations of vertices across 0..9 (mixing 0, 1, 2, 3, and 4 super-vertices).
        for a in 0..9 {
            for b in (a + 1)..9 {
                for c in (b + 1)..9 {
                    let sym_fp = sign(bw.orient3d_face_point([a, b, c], query));
                    let big_fp = sign(orient3d_exact(big_pt(a), big_pt(b), big_pt(c), query));

                    assert_eq!(
                        sym_fp, big_fp,
                        "orient3d_face_point mismatch on [{a},{b},{c}]"
                    );

                    for d in (c + 1)..9 {
                        let mut tv = [a, b, c, d];
                        let sym_o = sign(bw.orient3d_tet(tv));
                        let big_o =
                            sign(orient3d_exact(big_pt(a), big_pt(b), big_pt(c), big_pt(d)));

                        assert_eq!(sym_o, big_o, "orient3d_tet mismatch on {tv:?}");

                        if sym_o == 0 {
                            continue;
                        }

                        if sym_o < 0 {
                            tv.swap(2, 3);
                        }

                        let sym_in = bw.insphere_tet_point(tv, query);
                        let big_in = insphere3d_exact(
                            big_pt(tv[0]),
                            big_pt(tv[1]),
                            big_pt(tv[2]),
                            big_pt(tv[3]),
                            query,
                        ) > 0.0;

                        assert_eq!(sym_in, big_in, "insphere_tet_point mismatch on {tv:?}");
                    }
                }
            }
        }
    }
}
