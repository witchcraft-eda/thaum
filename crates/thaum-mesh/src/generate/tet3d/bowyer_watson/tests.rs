//! Topology, Hilbert ordering, bistellar flip, and symbolic infinity predicate tests.

use alloc::vec::Vec;

use crate::generate::predicates::{insphere3d_exact, orient3d_exact};

use super::engine::{BowyerWatson3D, sorted_face_key, tet_inward_faces};
use super::hilbert::{brio_hilbert3d_order, hilbert3d_key, splitmix64};
use super::symbolic::SUPER_DIRS;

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
                    let big_o = sign(orient3d_exact(big_pt(a), big_pt(b), big_pt(c), big_pt(d)));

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
