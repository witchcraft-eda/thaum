//! 3D Bowyer–Watson incremental Delaunay tetrahedralization engine, bistellar boundary recovery
//! flips, mesh extraction, and point-cloud / PLC tetrahedralization entry points.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;

use thaum::{Coordinate, Float, Magnitude};
use thaum_geometry::Point3;

use super::exudation::exude_slivers_3d;
use super::plc::{
    SurfacePlc3D, TetGenOptions, TetGenResult, point_inside_closed_surface, point_triangle_distance,
};
use crate::extrude::check_watertight_surface;
use crate::generate::predicates::{
    canonical_edge, compute_tet_quality, insphere3d_exact, orient3d_exact, tet_quality_report,
};
use crate::generate::refine::{RefinementOptions, refine_tetrahedra_rivara};
use crate::mesh::{
    BoundaryFace, BoundaryTag, Cell, Mesh, MeshError, RegionId, dot3, point_from_si, point_si, sub3,
};

// ---------------------------------------------------------------------------
// Internal 3D Bowyer–Watson incremental Delaunay tetrahedralization engine
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct BwTet {
    v: [usize; 4],
    alive: bool,
}

/// Four inward-oriented faces of positively oriented tetrahedron `[v0, v1, v2, v3]`.
///
/// Each face `[a, b, c]` satisfies `orient3d_exact(a, b, c, v_opp) > 0`.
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

struct BowyerWatson3D {
    pts: Vec<[f64; 3]>,
    super_start: usize,
    tets: Vec<BwTet>,
    face_to_tets: BTreeMap<[usize; 3], [Option<usize>; 2]>,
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
        let s = 32.0 * span;

        // Large regular-ish super-tetrahedron enclosing the entire bounding box strictly inside.
        let s0 = [cx - 3.0 * s, cy - 3.0 * s, cz - 3.0 * s];
        let s1 = [cx + 9.0 * s, cy - 3.0 * s, cz - 3.0 * s];
        let s2 = [cx - 3.0 * s, cy + 9.0 * s, cz - 3.0 * s];
        let s3 = [cx - 3.0 * s, cy - 3.0 * s, cz + 9.0 * s];

        let mut pts = Vec::with_capacity(input_pts.len() + 4);
        pts.push(s0);
        pts.push(s1);
        pts.push(s2);
        pts.push(s3);

        let mut bw = Self {
            pts,
            super_start: 0,
            tets: Vec::with_capacity(input_pts.len() * 8),
            face_to_tets: BTreeMap::new(),
        };

        let _ = bw.add_tet([0, 1, 2, 3]);

        for &p in input_pts {
            bw.insert_point(p)?;
        }

        Ok(bw)
    }

    fn is_super_vertex(&self, v: usize) -> bool {
        v >= self.super_start && v < self.super_start + 4
    }

    fn add_tet(&mut self, mut v: [usize; 4]) -> usize {
        if orient3d_exact(
            self.pts[v[0]],
            self.pts[v[1]],
            self.pts[v[2]],
            self.pts[v[3]],
        ) < 0.0
        {
            v.swap(2, 3);
        }

        let tid = self.tets.len();
        self.tets.push(BwTet { v, alive: true });

        for f in tet_inward_faces(v) {
            let key = sorted_face_key(f);
            let slot = self.face_to_tets.entry(key).or_insert([None, None]);

            if slot[0].is_none() {
                slot[0] = Some(tid);
            } else if slot[1].is_none() {
                slot[1] = Some(tid);
            }
        }

        tid
    }

    fn kill_tet(&mut self, tid: usize) {
        if !self.tets[tid].alive {
            return;
        }

        self.tets[tid].alive = false;
        let v = self.tets[tid].v;

        for f in tet_inward_faces(v) {
            let key = sorted_face_key(f);

            if let Some(slot) = self.face_to_tets.get_mut(&key) {
                if slot[0] == Some(tid) {
                    slot[0] = slot[1];
                    slot[1] = None;
                } else if slot[1] == Some(tid) {
                    slot[1] = None;
                }

                if slot[0].is_none() && slot[1].is_none() {
                    self.face_to_tets.remove(&key);
                }
            }
        }
    }

    fn neighbor_across_face(&self, tid: usize, f: [usize; 3]) -> Option<usize> {
        let key = sorted_face_key(f);
        let slot = self.face_to_tets.get(&key)?;

        if slot[0] == Some(tid) {
            slot[1]
        } else if slot[1] == Some(tid) {
            slot[0]
        } else {
            None
        }
    }

    /// Locate an alive tetrahedron containing `p` (including on its boundary faces/edges).
    fn locate_containing_tet(&self, p: [f64; 3]) -> Option<usize> {
        // Walk from the most recently created alive tetrahedron using visibility stepping,
        // falling back to a full scan if a coplanar cycle occurs.
        let mut current = self.tets.iter().rposition(|t| t.alive)?;

        for _ in 0..self.tets.len().min(512) {
            let v = self.tets[current].v;
            let mut next = None;

            for f in tet_inward_faces(v) {
                if orient3d_exact(self.pts[f[0]], self.pts[f[1]], self.pts[f[2]], p) < 0.0
                    && let Some(nb) = self.neighbor_across_face(current, f)
                {
                    next = Some(nb);
                    break;
                }
            }

            if let Some(nb) = next {
                current = nb;
            } else {
                let faces = tet_inward_faces(v);

                if faces.iter().all(|&f| {
                    orient3d_exact(self.pts[f[0]], self.pts[f[1]], self.pts[f[2]], p) >= 0.0
                }) {
                    return Some(current);
                }

                break;
            }
        }

        for (tid, tet) in self.tets.iter().enumerate() {
            if !tet.alive {
                continue;
            }

            let faces = tet_inward_faces(tet.v);

            if faces
                .iter()
                .all(|&f| orient3d_exact(self.pts[f[0]], self.pts[f[1]], self.pts[f[2]], p) >= 0.0)
            {
                return Some(tid);
            }
        }

        None
    }

    fn insert_point(&mut self, p: [f64; 3]) -> Result<usize, MeshError> {
        let Some(seed) = self.locate_containing_tet(p) else {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        };

        // Check if `p` coincides with an existing vertex of the containing tet.
        for &existing in &self.tets[seed].v {
            if self.pts[existing] == p {
                return Ok(existing);
            }
        }

        let vid = self.pts.len();
        self.pts.push(p);

        // 1. Flood-fill the Bowyer–Watson cavity from `seed` via face adjacency.
        let mut cavity: BTreeSet<usize> = BTreeSet::new();
        let mut stack = vec![seed];
        cavity.insert(seed);

        while let Some(tid) = stack.pop() {
            for f in tet_inward_faces(self.tets[tid].v) {
                if let Some(nb) = self.neighbor_across_face(tid, f)
                    && !cavity.contains(&nb)
                {
                    let nv = self.tets[nb].v;

                    // Include `nb` if `p` is strictly inside its circumsphere OR if `p` lies
                    // coplanar on the shared face `f` (ensuring face/edge splits remain strictly
                    // star-shaped).
                    let on_shared_face =
                        orient3d_exact(self.pts[f[0]], self.pts[f[1]], self.pts[f[2]], p) == 0.0;
                    let in_sphere = insphere3d_exact(
                        self.pts[nv[0]],
                        self.pts[nv[1]],
                        self.pts[nv[2]],
                        self.pts[nv[3]],
                        p,
                    ) > 0.0;

                    if in_sphere || on_shared_face {
                        cavity.insert(nb);
                        stack.push(nb);
                    }
                }
            }
        }

        // 2. Enforce strict star-shapedness of the cavity from `p`:
        //    - If a cavity boundary face has `orient3d(f, p) == 0`, expand across it so the
        //      coplanar face becomes interior and cancels cleanly.
        //    - If a cavity boundary face has `orient3d(f, p) < 0`, shrink by removing the cavity
        //      tet owning that face (never removing `seed`).
        for _ in 0..(self.tets.len() + 64) {
            let mut action_expand: Option<usize> = None;
            let mut action_shrink: Option<usize> = None;

            for &tid in &cavity {
                for f in tet_inward_faces(self.tets[tid].v) {
                    let nb = self.neighbor_across_face(tid, f);

                    if nb.is_some_and(|n| cavity.contains(&n)) {
                        continue;
                    }

                    let ori = orient3d_exact(self.pts[f[0]], self.pts[f[1]], self.pts[f[2]], p);

                    if ori < 0.0 && tid != seed {
                        action_shrink = Some(tid);
                        break;
                    } else if ori <= 0.0
                        && let Some(ext) = nb
                    {
                        action_expand = Some(ext);
                        break;
                    }
                }

                if action_shrink.is_some() || action_expand.is_some() {
                    break;
                }
            }

            if let Some(rm) = action_shrink {
                cavity.remove(&rm);
            } else if let Some(add) = action_expand {
                cavity.insert(add);
            } else {
                break;
            }
        }

        // 3. Extract the inward-oriented boundary faces of the finalized star-shaped cavity.
        let mut boundary_faces: Vec<[usize; 3]> = Vec::new();

        for &tid in &cavity {
            for f in tet_inward_faces(self.tets[tid].v) {
                let nb = self.neighbor_across_face(tid, f);

                if nb.is_some_and(|n| cavity.contains(&n)) {
                    continue;
                }

                if orient3d_exact(self.pts[f[0]], self.pts[f[1]], self.pts[f[2]], p) > 0.0 {
                    boundary_faces.push(f);
                }
            }
        }

        if boundary_faces.is_empty() {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        // 4. Replace cavity tets with star tets `[f[0], f[1], f[2], vid]`.
        for &tid in &cavity {
            self.kill_tet(tid);
        }

        for f in boundary_faces {
            let _ = self.add_tet([f[0], f[1], f[2], vid]);
        }

        Ok(vid)
    }

    fn has_edge(&self, u: usize, v: usize) -> bool {
        let target = canonical_edge(u, v);

        for tet in &self.tets {
            if !tet.alive {
                continue;
            }

            let tv = tet.v;
            let edges = [
                canonical_edge(tv[0], tv[1]),
                canonical_edge(tv[0], tv[2]),
                canonical_edge(tv[0], tv[3]),
                canonical_edge(tv[1], tv[2]),
                canonical_edge(tv[1], tv[3]),
                canonical_edge(tv[2], tv[3]),
            ];

            if edges.contains(&target) {
                return true;
            }
        }

        false
    }

    fn has_face(&self, f: [usize; 3]) -> bool {
        self.face_to_tets.contains_key(&sorted_face_key(f))
    }

    /// Attempt a single local 2-3 flip to recover missing edge `[u, v]`.
    fn try_recover_edge_23_flip(&mut self, u: usize, v: usize) -> bool {
        let mut candidate: Option<(usize, usize, [usize; 3])> = None;

        for (&face_key, slot) in &self.face_to_tets {
            let (Some(t1), Some(t2)) = (slot[0], slot[1]) else {
                continue;
            };

            let v1 = self.tets[t1].v;
            let v2 = self.tets[t2].v;

            let opp1 = v1.iter().copied().find(|x| !face_key.contains(x));
            let opp2 = v2.iter().copied().find(|x| !face_key.contains(x));

            if let (Some(o1), Some(o2)) = (opp1, opp2)
                && canonical_edge(o1, o2) == canonical_edge(u, v)
            {
                // Orient face `[a, b, c]` so `orient3d(a, b, c, o1) > 0` and `orient3d(a, b, c, o2) < 0`.
                let mut f = face_key;

                if orient3d_exact(self.pts[f[0]], self.pts[f[1]], self.pts[f[2]], self.pts[o1])
                    < 0.0
                {
                    f.swap(1, 2);
                }

                let new_tets = [
                    [f[0], f[1], o2, o1],
                    [f[1], f[2], o2, o1],
                    [f[2], f[0], o2, o1],
                ];

                let all_pos = new_tets.iter().all(|&nt| {
                    orient3d_exact(
                        self.pts[nt[0]],
                        self.pts[nt[1]],
                        self.pts[nt[2]],
                        self.pts[nt[3]],
                    ) > 0.0
                });

                if all_pos {
                    candidate = Some((t1, t2, f));
                    break;
                }
            }
        }

        if let Some((t1, t2, f)) = candidate {
            let v1 = self.tets[t1].v;
            let v2 = self.tets[t2].v;
            let fk = sorted_face_key(f);
            let o1 = v1.iter().copied().find(|x| !fk.contains(x)).unwrap();
            let o2 = v2.iter().copied().find(|x| !fk.contains(x)).unwrap();

            self.kill_tet(t1);
            self.kill_tet(t2);

            let _ = self.add_tet([f[0], f[1], o2, o1]);
            let _ = self.add_tet([f[1], f[2], o2, o1]);
            let _ = self.add_tet([f[2], f[0], o2, o1]);

            return true;
        }

        false
    }

    /// Attempt a single local 3-2 flip to recover missing triangular face `[a, b, c]`.
    fn try_recover_face_32_flip(&mut self, face: [usize; 3]) -> bool {
        let [a, b, c] = face;

        // Look for an edge `[d, e]` whose star consists of exactly the 3 tets
        // `{d, e, a, b}`, `{d, e, b, c}`, `{d, e, c, a}`.
        let mut edge_stars: BTreeMap<[usize; 2], Vec<usize>> = BTreeMap::new();

        for (tid, tet) in self.tets.iter().enumerate() {
            if !tet.alive {
                continue;
            }

            let tv = tet.v;
            let shared = tv.iter().filter(|x| face.contains(x)).count();

            if shared == 2 {
                let mut others = [0_usize; 2];
                let mut k = 0;

                for &x in &tv {
                    if !face.contains(&x) {
                        others[k] = x;
                        k += 1;
                    }
                }

                edge_stars
                    .entry(canonical_edge(others[0], others[1]))
                    .or_default()
                    .push(tid);
            }
        }

        for ([d, e], star) in edge_stars {
            if star.len() != 3 {
                continue;
            }

            // Confirm no other alive tet contains edge `[d, e]`.
            let total_star = self
                .tets
                .iter()
                .filter(|t| t.alive && t.v.contains(&d) && t.v.contains(&e))
                .count();

            if total_star != 3 {
                continue;
            }

            let o_d = orient3d_exact(self.pts[a], self.pts[b], self.pts[c], self.pts[d]);
            let o_e = orient3d_exact(self.pts[a], self.pts[b], self.pts[c], self.pts[e]);

            if o_d * o_e < 0.0 {
                let (top, bot) = if o_d > 0.0 { (d, e) } else { (e, d) };

                for tid in star {
                    self.kill_tet(tid);
                }

                let _ = self.add_tet([a, b, c, top]);
                let _ = self.add_tet([a, c, b, bot]);

                return true;
            }
        }

        false
    }
}

/// Map from sorted canonical boundary triangle keys to `(outward_face, tag)`.
type ExplicitBoundaryMap = BTreeMap<[usize; 3], ([usize; 3], BoundaryTag)>;

/// Extract validated positively oriented tetrahedral `Mesh<F>` from a `BowyerWatson3D` filtered
/// by an interior tet predicate `keep_tet`, compacting vertices and attaching boundary faces.
fn build_mesh_from_bw<F>(
    bw: &BowyerWatson3D,
    keep_tets: &[usize],
    region: RegionId,
    explicit_boundary: Option<&ExplicitBoundaryMap>,
    default_boundary_tag: BoundaryTag,
) -> Result<Mesh<F>, MeshError> {
    if keep_tets.is_empty() {
        return Err(MeshError::EmptyMesh);
    }

    let mut vert_remap: BTreeMap<usize, usize> = BTreeMap::new();
    let mut vertices: Vec<Point3<F>> = Vec::new();
    let mut cells: Vec<Cell> = Vec::with_capacity(keep_tets.len());
    let mut face_counts: BTreeMap<[usize; 3], (usize, [usize; 3])> = BTreeMap::new();

    for &tid in keep_tets {
        let mut raw = bw.tets[tid].v;

        if orient3d_exact(
            bw.pts[raw[0]],
            bw.pts[raw[1]],
            bw.pts[raw[2]],
            bw.pts[raw[3]],
        ) <= 0.0
        {
            raw.swap(2, 3);
        }

        let mut mapped = [0_usize; 4];

        for (slot, old_v) in raw.into_iter().enumerate() {
            let new_v = *vert_remap.entry(old_v).or_insert_with(|| {
                let id = vertices.len();
                vertices.push(point_from_si(bw.pts[old_v]));
                id
            });

            mapped[slot] = new_v;
        }

        for f in tet_outward_faces(raw) {
            let key = sorted_face_key(f);

            face_counts
                .entry(key)
                .and_modify(|e| e.0 += 1)
                .or_insert((1, f));
        }

        cells.push(Cell::tetrahedron(mapped, region));
    }

    let mut boundary_faces = Vec::new();

    for (key, (count, raw_f)) in face_counts {
        if count != 1 {
            continue;
        }

        let tag = explicit_boundary
            .and_then(|map| map.get(&key).map(|&(_, t)| t))
            .unwrap_or(default_boundary_tag);

        let mapped_f = [
            vert_remap[&raw_f[0]],
            vert_remap[&raw_f[1]],
            vert_remap[&raw_f[2]],
        ];
        boundary_faces.push(BoundaryFace::triangle(mapped_f, tag));
    }

    Mesh::new(vertices, cells, boundary_faces)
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

    let mut keep_tets = Vec::new();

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

    // Because BowyerWatson3D reserves indices `0..4` for the super-tetrahedron, PLC vertex `i`
    // lives at index `4 + i`.
    let offset = 4_usize;
    let mut req_faces: Vec<([usize; 3], BoundaryTag)> = plc
        .faces()
        .iter()
        .zip(plc.face_tags().iter())
        .map(|(&[a, b, c], &tag)| ([a + offset, b + offset, c + offset], tag))
        .collect();

    // Optional interior Steiner lattice seeding strictly inside the PLC.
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

        let clearance = 0.35 * spacing;
        let nx = Float::floor((max_c[0] - min_c[0]) / spacing) as usize;
        let ny = Float::floor((max_c[1] - min_c[1]) / spacing) as usize;
        let nz = Float::floor((max_c[2] - min_c[2]) / spacing) as usize;

        for iz in 1..nz {
            let z = min_c[2] + (iz as f64) * spacing;

            for iy in 1..ny {
                let y = min_c[1] + (iy as f64) * spacing;

                for ix in 1..nx {
                    let x = min_c[0] + (ix as f64) * spacing;
                    let candidate = [x, y, z];

                    if point_inside_closed_surface(candidate, &bw.pts, &req_faces) {
                        let min_dist = req_faces
                            .iter()
                            .map(|&(f, _)| {
                                point_triangle_distance(
                                    candidate,
                                    bw.pts[f[0]],
                                    bw.pts[f[1]],
                                    bw.pts[f[2]],
                                )
                            })
                            .fold(f64::INFINITY, Float::min);

                        if min_dist >= clearance {
                            let _ = bw.insert_point(candidate)?;
                        }
                    }
                }
            }
        }
    }

    // Boundary recovery loop: recover missing boundary edges first (2-3 flips + midpoint splits),
    // then missing boundary faces (3-2 flips + longest-edge midpoint splits).
    let mut steiner_used = 0_usize;

    loop {
        // 1. Find any missing boundary edge.
        let mut missing_edge: Option<[usize; 2]> = None;

        'edge_search: for &(f, _) in &req_faces {
            for [u, v] in [[f[0], f[1]], [f[1], f[2]], [f[2], f[0]]] {
                if !bw.has_edge(u, v) {
                    missing_edge = Some(canonical_edge(u, v));
                    break 'edge_search;
                }
            }
        }

        if let Some([u, v]) = missing_edge {
            if bw.try_recover_edge_23_flip(u, v) {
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

            split_required_faces_on_edge(&mut req_faces, u, v, mid_id);
            continue;
        }

        // 2. Find any missing boundary face.
        let mut missing_face: Option<[usize; 3]> = None;

        for &(f, _) in &req_faces {
            if !bw.has_face(f) {
                missing_face = Some(f);
                break;
            }
        }

        if let Some(f) = missing_face {
            if bw.try_recover_face_32_flip(f) {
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

            split_required_faces_on_edge(&mut req_faces, u, v, mid_id);
            continue;
        }

        break;
    }

    // Build boundary tag map and keep strictly interior tetrahedra classified by exact 3D solid
    // angle winding number.
    let mut boundary_map: BTreeMap<[usize; 3], ([usize; 3], BoundaryTag)> = BTreeMap::new();

    for &(f, tag) in &req_faces {
        boundary_map.insert(sorted_face_key(f), (f, tag));
    }

    let mut keep_tets = Vec::new();

    for (tid, tet) in bw.tets.iter().enumerate() {
        if !tet.alive {
            continue;
        }

        if tet.v.iter().any(|&v| bw.is_super_vertex(v)) {
            continue;
        }

        let p0 = bw.pts[tet.v[0]];
        let p1 = bw.pts[tet.v[1]];
        let p2 = bw.pts[tet.v[2]];
        let p3 = bw.pts[tet.v[3]];

        let centroid = [
            0.25 * (p0[0] + p1[0] + p2[0] + p3[0]),
            0.25 * (p0[1] + p1[1] + p2[1] + p3[1]),
            0.25 * (p0[2] + p1[2] + p2[2] + p3[2]),
        ];

        if point_inside_closed_surface(centroid, &bw.pts, &req_faces) {
            keep_tets.push(tid);
        }
    }

    let mut mesh = build_mesh_from_bw(
        &bw,
        &keep_tets,
        options.region,
        Some(&boundary_map),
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

fn split_required_faces_on_edge(
    req_faces: &mut Vec<([usize; 3], BoundaryTag)>,
    u: usize,
    v: usize,
    mid: usize,
) {
    let target = canonical_edge(u, v);
    let mut updated = Vec::with_capacity(req_faces.len() + 2);

    for &(f, tag) in req_faces.iter() {
        if canonical_edge(f[0], f[1]) == target {
            updated.push(([f[0], mid, f[2]], tag));
            updated.push(([mid, f[1], f[2]], tag));
        } else if canonical_edge(f[1], f[2]) == target {
            updated.push(([f[0], f[1], mid], tag));
            updated.push(([f[0], mid, f[2]], tag));
        } else if canonical_edge(f[2], f[0]) == target {
            updated.push(([f[0], f[1], mid], tag));
            updated.push(([mid, f[1], f[2]], tag));
        } else {
            updated.push((f, tag));
        }
    }

    *req_faces = updated;
}
