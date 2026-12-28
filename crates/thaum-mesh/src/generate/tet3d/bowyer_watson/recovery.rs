//! Boundary recovery tracker and public 3D point-cloud / PLC tetrahedralization entry points.

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::vec;
use alloc::vec::Vec;

use thaum::{Coordinate, Float, Magnitude};
use thaum_geometry::Point3;

use crate::extrude::check_watertight_surface;
use crate::generate::predicates::{canonical_edge, compute_tet_quality, tet_quality_report};
use crate::generate::refine::{RefinementOptions, refine_tetrahedra_rivara};
use crate::generate::tet3d::exudation::exude_slivers_3d;
use crate::generate::tet3d::plc::{
    SurfaceBvh3D, SurfacePlc3D, TetGenOptions, TetGenResult, point_inside_closed_surface,
};
use crate::mesh::{BoundaryTag, MeshError, RegionId, dot3, point_si, sub3};

use super::engine::{BowyerWatson3D, build_mesh_from_bw, sorted_face_key};
use super::hilbert::brio_hilbert3d_order;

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

/// Generate a conforming 3D tetrahedral [`Mesh`](crate::Mesh) bounded by a closed triangular
/// [`SurfacePlc3D`] using exact-predicate 3D Bowyer–Watson tetrahedralization, bistellar-flip +
/// Steiner boundary recovery, optional Rivara h-adaptive sizing refinement, and volume-preserving
/// sliver exudation.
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
