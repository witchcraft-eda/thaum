//! Volume-preserving 3D tetrahedral sliver exudation via interior 2-3 face flips, 3-2 edge flips,
//! and max-min dihedral interior vertex relocation.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;

use thaum::Float;
use thaum_geometry::Point3;

use super::bowyer_watson::{sorted_face_key, tet_outward_faces};
use crate::generate::predicates::{canonical_edge, compute_tet_quality, orient3d_exact};
use crate::mesh::{Cell, CellVertices, Mesh, MeshError, RegionId, point_from_si, point_si};

/// Optimize a conforming 3D tetrahedral [`Mesh`] to eliminate slivers and raise the worst dihedral
/// angle using interior 2-3 face flips, 3-2 edge flips, and max-min dihedral interior vertex
/// relocation.
///
/// Strictly preserves all exterior boundary surfaces, boundary tags, inter-region material
/// interfaces, total physical volume, and positive Jacobian orientations across every element.
///
/// Returns `(optimized_mesh, operations_applied)`.
///
/// # Errors
///
/// Returns [`MeshError::UnsupportedCellKind`] if any cell is not a tetrahedron, or
/// [`MeshError::InvalidGridDimensions`] if `min_dihedral_deg` is outside `[0.0, 70.0]`.
pub fn exude_slivers_3d<F>(
    mesh: &Mesh<F>,
    min_dihedral_deg: f64,
    max_passes: usize,
) -> Result<(Mesh<F>, usize), MeshError> {
    if !min_dihedral_deg.is_finite() || !(0.0..=70.0).contains(&min_dihedral_deg) {
        return Err(MeshError::InvalidGridDimensions);
    }

    let mut pts: Vec<[f64; 3]> = mesh.vertices().iter().map(|&p| point_si(p)).collect();
    let mut tets: Vec<([usize; 4], RegionId, bool)> = Vec::with_capacity(mesh.cell_count());

    for cell in mesh.cells() {
        let CellVertices::Tetrahedron(mut v) = cell.vertices else {
            return Err(MeshError::UnsupportedCellKind {
                expected: "Tetrahedron",
                actual: cell.kind(),
            });
        };

        if orient3d_exact(pts[v[0]], pts[v[1]], pts[v[2]], pts[v[3]]) < 0.0 {
            v.swap(2, 3);
        }

        tets.push((v, cell.region, true));
    }

    if max_passes == 0 || min_dihedral_deg == 0.0 {
        return Ok((mesh.clone(), 0));
    }

    // Identify pinned vertices (all exterior boundary vertices and all inter-region interface
    // vertices) so geometry and material interfaces are preserved bit-for-bit.
    let mut face_regions: BTreeMap<[usize; 3], Vec<RegionId>> = BTreeMap::new();

    for &(v, region, _) in &tets {
        for f in tet_outward_faces(v) {
            face_regions
                .entry(sorted_face_key(f))
                .or_default()
                .push(region);
        }
    }

    let mut pinned_vertices: BTreeSet<usize> = BTreeSet::new();

    for (&face_key, regs) in &face_regions {
        let is_boundary_or_interface = regs.len() != 2 || regs[0] != regs[1];

        if is_boundary_or_interface {
            for v in face_key {
                pinned_vertices.insert(v);
            }
        }
    }

    let mut total_ops = 0_usize;

    for _pass in 0..max_passes {
        let mut pass_ops = 0_usize;

        // Phase A: Interior 2-3 face flips on sliver pairs sharing a same-region interior face.
        let mut face_adj: BTreeMap<[usize; 3], Vec<usize>> = BTreeMap::new();

        for (tid, &(v, _, alive)) in tets.iter().enumerate() {
            if !alive {
                continue;
            }

            for f in tet_outward_faces(v) {
                face_adj.entry(sorted_face_key(f)).or_default().push(tid);
            }
        }

        let mut existing_edges: BTreeSet<[usize; 2]> = BTreeSet::new();

        for &(v, _, alive) in &tets {
            if !alive {
                continue;
            }

            for [a, b] in [
                [v[0], v[1]],
                [v[0], v[2]],
                [v[0], v[3]],
                [v[1], v[2]],
                [v[1], v[3]],
                [v[2], v[3]],
            ] {
                existing_edges.insert(canonical_edge(a, b));
            }
        }

        for (face_key, owners) in face_adj {
            if owners.len() != 2 {
                continue;
            }

            let t1 = owners[0];
            let t2 = owners[1];

            if !tets[t1].2 || !tets[t2].2 || tets[t1].1 != tets[t2].1 {
                continue;
            }

            let region = tets[t1].1;
            let v1 = tets[t1].0;
            let v2 = tets[t2].0;

            let Some(q1) = compute_tet_quality(pts[v1[0]], pts[v1[1]], pts[v1[2]], pts[v1[3]])
            else {
                continue;
            };
            let Some(q2) = compute_tet_quality(pts[v2[0]], pts[v2[1]], pts[v2[2]], pts[v2[3]])
            else {
                continue;
            };

            let old_min = Float::min(q1.min_dihedral_deg, q2.min_dihedral_deg);

            if old_min >= min_dihedral_deg {
                continue;
            }

            let Some(o1) = v1.iter().copied().find(|x| !face_key.contains(x)) else {
                continue;
            };
            let Some(o2) = v2.iter().copied().find(|x| !face_key.contains(x)) else {
                continue;
            };

            // Avoid creating a duplicate interior edge already present elsewhere in the mesh.
            let new_edge = canonical_edge(o1, o2);

            if existing_edges.contains(&new_edge) {
                continue;
            }

            let mut f = face_key;

            if orient3d_exact(pts[f[0]], pts[f[1]], pts[f[2]], pts[o1]) < 0.0 {
                f.swap(1, 2);
            }

            let candidates = [
                [f[0], f[1], o2, o1],
                [f[1], f[2], o2, o1],
                [f[2], f[0], o2, o1],
            ];

            let mut new_min = 180.0_f64;
            let mut valid = true;

            for &nt in &candidates {
                if orient3d_exact(pts[nt[0]], pts[nt[1]], pts[nt[2]], pts[nt[3]]) <= 0.0 {
                    valid = false;
                    break;
                }

                let Some(q) = compute_tet_quality(pts[nt[0]], pts[nt[1]], pts[nt[2]], pts[nt[3]])
                else {
                    valid = false;
                    break;
                };

                new_min = Float::min(new_min, q.min_dihedral_deg);
            }

            if valid && new_min > old_min + 1e-4 {
                tets[t1].2 = false;
                tets[t2].2 = false;

                for nt in candidates {
                    tets.push((nt, region, true));
                }

                existing_edges.insert(new_edge);
                pass_ops += 1;
            }
        }

        // Phase B: Interior 3-2 edge flips on degree-3 same-region interior edges incident to a
        // sliver tet.
        let mut edge_stars: BTreeMap<[usize; 2], Vec<usize>> = BTreeMap::new();

        for (tid, &(v, _, alive)) in tets.iter().enumerate() {
            if !alive {
                continue;
            }

            for [a, b] in [
                [v[0], v[1]],
                [v[0], v[2]],
                [v[0], v[3]],
                [v[1], v[2]],
                [v[1], v[3]],
                [v[2], v[3]],
            ] {
                edge_stars
                    .entry(canonical_edge(a, b))
                    .or_default()
                    .push(tid);
            }
        }

        for ([d, e], star) in edge_stars {
            if star.len() != 3 {
                continue;
            }

            // Never collapse an edge where both endpoints lie on a boundary/interface face
            // unless we verify the edge itself is strictly interior (no boundary face contains it).
            if pinned_vertices.contains(&d) && pinned_vertices.contains(&e) {
                continue;
            }

            if !star.iter().all(|&tid| tets[tid].2) {
                continue;
            }

            let region = tets[star[0]].1;

            if !star.iter().all(|&tid| tets[tid].1 == region) {
                continue;
            }

            let mut old_min = 180.0_f64;
            let mut ring_verts: Vec<usize> = Vec::new();
            let mut valid_star = true;

            for &tid in &star {
                let tv = tets[tid].0;
                let Some(q) = compute_tet_quality(pts[tv[0]], pts[tv[1]], pts[tv[2]], pts[tv[3]])
                else {
                    valid_star = false;
                    break;
                };

                old_min = Float::min(old_min, q.min_dihedral_deg);

                for &v in &tv {
                    if v != d && v != e && !ring_verts.contains(&v) {
                        ring_verts.push(v);
                    }
                }
            }

            if !valid_star || old_min >= min_dihedral_deg || ring_verts.len() != 3 {
                continue;
            }

            let mut a = ring_verts[0];
            let mut b = ring_verts[1];
            let c = ring_verts[2];

            let o_d = orient3d_exact(pts[a], pts[b], pts[c], pts[d]);
            let o_e = orient3d_exact(pts[a], pts[b], pts[c], pts[e]);

            if o_d * o_e >= 0.0 {
                continue;
            }

            if o_d < 0.0 {
                core::mem::swap(&mut a, &mut b);
            }

            let t_top = [a, b, c, d];
            let t_bot = [a, c, b, e];

            if orient3d_exact(pts[t_top[0]], pts[t_top[1]], pts[t_top[2]], pts[t_top[3]]) <= 0.0
                || orient3d_exact(pts[t_bot[0]], pts[t_bot[1]], pts[t_bot[2]], pts[t_bot[3]]) <= 0.0
            {
                continue;
            }

            let (Some(qt), Some(qb)) = (
                compute_tet_quality(pts[t_top[0]], pts[t_top[1]], pts[t_top[2]], pts[t_top[3]]),
                compute_tet_quality(pts[t_bot[0]], pts[t_bot[1]], pts[t_bot[2]], pts[t_bot[3]]),
            ) else {
                continue;
            };

            let new_min = Float::min(qt.min_dihedral_deg, qb.min_dihedral_deg);

            if new_min > old_min + 1e-4 {
                for &tid in &star {
                    tets[tid].2 = false;
                }

                tets.push((t_top, region, true));
                tets.push((t_bot, region, true));
                pass_ops += 1;
            }
        }

        // Phase C: Smart max-min dihedral interior vertex relocation for unpinned interior
        // vertices incident to a sliver tetrahedron.
        let mut vert_tets: Vec<Vec<usize>> = vec![Vec::new(); pts.len()];

        for (tid, &(v, _, alive)) in tets.iter().enumerate() {
            if !alive {
                continue;
            }

            for vi in v {
                vert_tets[vi].push(tid);
            }
        }

        for vid in 0..pts.len() {
            if pinned_vertices.contains(&vid) || vert_tets[vid].is_empty() {
                continue;
            }

            let mut worst_before = 180.0_f64;
            let mut neighbor_verts: BTreeSet<usize> = BTreeSet::new();

            for &tid in &vert_tets[vid] {
                let tv = tets[tid].0;

                if let Some(q) = compute_tet_quality(pts[tv[0]], pts[tv[1]], pts[tv[2]], pts[tv[3]])
                {
                    worst_before = Float::min(worst_before, q.min_dihedral_deg);
                }

                for &nv in &tv {
                    if nv != vid {
                        neighbor_verts.insert(nv);
                    }
                }
            }

            if worst_before >= min_dihedral_deg || neighbor_verts.is_empty() {
                continue;
            }

            let mut avg = [0.0_f64; 3];

            for &nv in &neighbor_verts {
                avg[0] += pts[nv][0];
                avg[1] += pts[nv][1];
                avg[2] += pts[nv][2];
            }

            let inv_n = 1.0 / (neighbor_verts.len() as f64);
            let target = [avg[0] * inv_n, avg[1] * inv_n, avg[2] * inv_n];
            let orig = pts[vid];

            let mut best_pos = orig;
            let mut best_worst = worst_before;

            for alpha in [0.5_f64, 0.25, 0.125] {
                let cand = [
                    orig[0] + alpha * (target[0] - orig[0]),
                    orig[1] + alpha * (target[1] - orig[1]),
                    orig[2] + alpha * (target[2] - orig[2]),
                ];
                pts[vid] = cand;

                let mut cand_worst = 180.0_f64;
                let mut ok = true;

                for &tid in &vert_tets[vid] {
                    let tv = tets[tid].0;

                    if orient3d_exact(pts[tv[0]], pts[tv[1]], pts[tv[2]], pts[tv[3]]) <= 0.0 {
                        ok = false;
                        break;
                    }

                    let Some(q) =
                        compute_tet_quality(pts[tv[0]], pts[tv[1]], pts[tv[2]], pts[tv[3]])
                    else {
                        ok = false;
                        break;
                    };

                    cand_worst = Float::min(cand_worst, q.min_dihedral_deg);
                }

                if ok && cand_worst > best_worst + 1e-4 {
                    best_worst = cand_worst;
                    best_pos = cand;
                }
            }

            pts[vid] = best_pos;

            if best_pos != orig {
                pass_ops += 1;
            }
        }

        total_ops += pass_ops;

        if pass_ops == 0 {
            break;
        }
    }

    let vertices: Vec<Point3<F>> = pts.into_iter().map(point_from_si).collect();
    let cells: Vec<Cell> = tets
        .into_iter()
        .filter(|&(_, _, alive)| alive)
        .map(|(v, region, _)| Cell::tetrahedron(v, region))
        .collect();
    let boundary_faces = Vec::from(mesh.boundary_faces());

    let optimized = Mesh::new(vertices, cells, boundary_faces)?;

    Ok((optimized, total_ops))
}
