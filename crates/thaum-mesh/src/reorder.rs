//! Public locality-preserving DOF and cell renumbering algorithms: 2D/3D Hilbert space-filling
//! curves (`SFC`), 3D Morton (Z-order) space-filling curves, Reverse Cuthill–McKee (`RCM`) graph
//! bandwidth reduction, and sparse-matrix bandwidth/profile diagnostics.
//!
//! All routines are `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]`.

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use thaum::{Elementary, Float};

use crate::fem::SparseCsrMatrix;
use crate::mesh::{BoundaryFace, BoundaryVertices, Cell, CellVertices, Mesh, MeshError, point_si};

/// Bandwidth, skyline profile, and edge-span locality metrics for a square [`SparseCsrMatrix`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BandwidthStats {
    /// Maximum index distance `max_{(i,j): A_{ij} != 0} |i - j|`.
    pub half_bandwidth: usize,
    /// Lower-triangle skyline / envelope profile `∑_i (i - min_{j: A_{ij} != 0} j)`.
    pub profile: usize,
    /// Root-mean-square off-diagonal index distance `sqrt(mean |i - j|²)`.
    pub rms_bandwidth: f64,
    /// Arithmetic mean off-diagonal index distance `mean |i - j|` (cache-locality metric).
    pub mean_edge_span: f64,
}

/// Compute bandwidth, skyline profile, and mean off-diagonal span statistics for `matrix`.
pub fn bandwidth_stats(matrix: &SparseCsrMatrix) -> BandwidthStats {
    let nrows = matrix.nrows();

    if nrows == 0 || matrix.nnz() == 0 {
        return BandwidthStats::default();
    }

    let mut half_bandwidth = 0_usize;
    let mut profile = 0_usize;
    let mut sum_span = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut off_diag_count = 0_u64;

    for r in 0..nrows {
        let mut min_col = r;

        for (c, _) in matrix.row_entries(r) {
            if c < min_col {
                min_col = c;
            }

            let dist = r.abs_diff(c);

            if dist > half_bandwidth {
                half_bandwidth = dist;
            }

            if r != c {
                let d = dist as f64;
                sum_span += d;
                sum_sq += d * d;
                off_diag_count += 1;
            }
        }

        profile += r - min_col;
    }

    let (rms_bandwidth, mean_edge_span) = if off_diag_count > 0 {
        let denom = off_diag_count as f64;
        (Elementary::sqrt(sum_sq / denom), sum_span / denom)
    } else {
        (0.0, 0.0)
    };

    BandwidthStats {
        half_bandwidth,
        profile,
        rms_bandwidth,
        mean_edge_span,
    }
}

/// Compute a 2D Hilbert space-filling curve index for `bits`-bit coordinates `(x, y)`
/// (`1 <= bits <= 31`, producing a `2 * bits`-bit key).
#[inline]
pub fn hilbert_key_2d(mut x: u32, mut y: u32, bits: u32) -> u64 {
    let b = bits.clamp(1, 31);
    let mut key = 0_u64;
    let mut s = 1_u32 << (b - 1);

    while s > 0 {
        let rx = u32::from((x & s) != 0);
        let ry = u32::from((y & s) != 0);
        let quad = ((3 * rx) ^ ry) as u64;
        key = (key << 2) | quad;

        // Rotate/flip quadrant (rx, ry) in place.
        if ry == 0 {
            if rx == 1 {
                let mask = s - 1;
                x = mask.wrapping_sub(x & mask);
                y = mask.wrapping_sub(y & mask);
            }

            core::mem::swap(&mut x, &mut y);
        }

        s >>= 1;
    }

    key
}

/// Compute a 63-bit 3D Hilbert space-filling curve index for 21-bit integer coordinates
/// `(x, y, z)` using Skilling's (2004) Gray-code inverse transform.
#[inline]
pub fn hilbert_key_3d(x: u32, y: u32, z: u32) -> u64 {
    const BITS: u32 = 21;
    const MASK: u32 = (1_u32 << BITS) - 1;

    let mut coords = [x & MASK, y & MASK, z & MASK];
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
            | (u64::from((coords[0] >> bit) & 1) << 2)
            | (u64::from((coords[1] >> bit) & 1) << 1)
            | u64::from((coords[2] >> bit) & 1);
    }

    key
}

/// Spread the low 21 bits of `v` so each bit occupies positions `3 * k` in a 63-bit word.
#[inline]
const fn split_by_3_bits(v: u32) -> u64 {
    let mut x = (v as u64) & 0x001f_ffff;
    x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    (x | (x << 2)) & 0x1249_2492_4924_9249
}

/// Compute a 63-bit 3D Morton (Z-order) space-filling curve key by interleaving the low 21 bits
/// of `(x, y, z)`.
#[inline]
pub const fn morton_key_3d(x: u32, y: u32, z: u32) -> u64 {
    (split_by_3_bits(x) << 2) | (split_by_3_bits(y) << 1) | split_by_3_bits(z)
}

/// Compute a 2D Hilbert space-filling curve ordering `order` (`order[new_idx] = old_idx`) for
/// 2D coordinates `points`.
///
/// Ties are broken deterministically by original index.
///
/// # Errors
///
/// Returns [`MeshError::NonFiniteCoordinate`] if any coordinate in `points` is `NaN` or infinite.
pub fn renumber_hilbert_2d(points: &[[f64; 2]]) -> Result<Vec<usize>, MeshError> {
    const BITS: u32 = 31;
    const MAX_COORD: f64 = ((1_u32 << BITS) - 1) as f64;

    if points.is_empty() {
        return Ok(Vec::new());
    }

    let mut min_c = [f64::INFINITY; 2];
    let mut max_c = [f64::NEG_INFINITY; 2];

    for p in points {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        min_c[0] = Float::min(min_c[0], p[0]);
        min_c[1] = Float::min(min_c[1], p[1]);
        max_c[0] = Float::max(max_c[0], p[0]);
        max_c[1] = Float::max(max_c[1], p[1]);
    }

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
    ];

    let mut keyed: Vec<(u64, usize)> = points
        .iter()
        .enumerate()
        .map(|(idx, p)| {
            let ix = Float::clamp((p[0] - min_c[0]) * inv_ext[0], 0.0, MAX_COORD) as u32;
            let iy = Float::clamp((p[1] - min_c[1]) * inv_ext[1], 0.0, MAX_COORD) as u32;
            (hilbert_key_2d(ix, iy, BITS), idx)
        })
        .collect();

    keyed.sort_unstable();

    Ok(keyed.into_iter().map(|(_, idx)| idx).collect())
}

/// Compute a 3D Hilbert space-filling curve ordering `order` (`order[new_idx] = old_idx`) for
/// 3D coordinates `points`.
///
/// Ties are broken deterministically by original index.
///
/// # Errors
///
/// Returns [`MeshError::NonFiniteCoordinate`] if any coordinate in `points` is `NaN` or infinite.
pub fn renumber_hilbert_3d(points: &[[f64; 3]]) -> Result<Vec<usize>, MeshError> {
    renumber_sfc_3d(points, hilbert_key_3d)
}

/// Compute a 3D Morton (Z-order) space-filling curve ordering `order` (`order[new_idx] = old_idx`)
/// for 3D coordinates `points`.
///
/// Ties are broken deterministically by original index.
///
/// # Errors
///
/// Returns [`MeshError::NonFiniteCoordinate`] if any coordinate in `points` is `NaN` or infinite.
pub fn renumber_morton_3d(points: &[[f64; 3]]) -> Result<Vec<usize>, MeshError> {
    renumber_sfc_3d(points, morton_key_3d)
}

fn renumber_sfc_3d(
    points: &[[f64; 3]],
    key_fn: impl Fn(u32, u32, u32) -> u64,
) -> Result<Vec<usize>, MeshError> {
    const MAX_COORD: f64 = ((1_u32 << 21) - 1) as f64;

    if points.is_empty() {
        return Ok(Vec::new());
    }

    let mut min_c = [f64::INFINITY; 3];
    let mut max_c = [f64::NEG_INFINITY; 3];

    for p in points {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        for axis in 0..3 {
            min_c[axis] = Float::min(min_c[axis], p[axis]);
            max_c[axis] = Float::max(max_c[axis], p[axis]);
        }
    }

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

    let mut keyed: Vec<(u64, usize)> = points
        .iter()
        .enumerate()
        .map(|(idx, p)| {
            let ix = Float::clamp((p[0] - min_c[0]) * inv_ext[0], 0.0, MAX_COORD) as u32;
            let iy = Float::clamp((p[1] - min_c[1]) * inv_ext[1], 0.0, MAX_COORD) as u32;
            let iz = Float::clamp((p[2] - min_c[2]) * inv_ext[2], 0.0, MAX_COORD) as u32;
            (key_fn(ix, iy, iz), idx)
        })
        .collect();

    keyed.sort_unstable();

    Ok(keyed.into_iter().map(|(_, idx)| idx).collect())
}

/// Compute a Reverse Cuthill–McKee (`RCM`) bandwidth- and profile-reducing permutation `order`
/// (`order[new_idx] = old_idx`) on the symmetrized adjacency graph of a square [`SparseCsrMatrix`].
///
/// Uses George–Liu pseudo-peripheral node selection within every connected component, sorting
/// BFS frontiers by ascending node degree and reversing each component's traversal order.
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `matrix` is not square.
pub fn renumber_rcm_csr(matrix: &SparseCsrMatrix) -> Result<Vec<usize>, MeshError> {
    if matrix.nrows() != matrix.ncols() {
        return Err(MeshError::FieldLengthMismatch {
            expected: matrix.nrows(),
            actual: matrix.ncols(),
        });
    }

    let n = matrix.nrows();

    if n == 0 {
        return Ok(Vec::new());
    }

    // Build symmetrized adjacency list (ignoring self-loops).
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];

    for r in 0..n {
        for (c, _) in matrix.row_entries(r) {
            if r != c {
                adj[r].push(c);
                adj[c].push(r);
            }
        }
    }

    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    let degrees: Vec<usize> = adj.iter().map(Vec::len).collect();

    // Pre-sort neighbor lists by ascending degree (breaking ties by index) for fast RCM BFS.
    for nbrs in &mut adj {
        nbrs.sort_unstable_by_key(|&v| (degrees[v], v));
    }

    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut bfs_queue = VecDeque::new();
    let mut level_dist = vec![usize::MAX; n];
    let mut comp_nodes = Vec::new();

    for seed in 0..n {
        if visited[seed] {
            continue;
        }

        // Discover connected component and select a minimum-degree starting candidate.
        comp_nodes.clear();
        bfs_queue.clear();
        bfs_queue.push_back(seed);
        level_dist[seed] = 0;

        while let Some(u) = bfs_queue.pop_front() {
            comp_nodes.push(u);

            for &v in &adj[u] {
                if level_dist[v] == usize::MAX {
                    level_dist[v] = 0;
                    bfs_queue.push_back(v);
                }
            }
        }

        for &u in &comp_nodes {
            level_dist[u] = usize::MAX;
        }

        if comp_nodes.len() == 1 {
            visited[seed] = true;
            order.push(seed);
            continue;
        }

        let mut start = comp_nodes[0];

        for &u in &comp_nodes[1..] {
            if degrees[u] < degrees[start] {
                start = u;
            }
        }

        // George–Liu pseudo-peripheral node refinement.
        let mut best_depth = 0_usize;

        for _ in 0..8 {
            let (depth, far_node) =
                bfs_level_depth(start, &adj, &degrees, &mut level_dist, &mut bfs_queue);

            if depth > best_depth {
                best_depth = depth;
                start = far_node;
            } else {
                break;
            }
        }

        // Cuthill–McKee BFS from pseudo-peripheral `start`, then reverse for RCM.
        let comp_start = order.len();
        visited[start] = true;
        bfs_queue.clear();
        bfs_queue.push_back(start);

        while let Some(u) = bfs_queue.pop_front() {
            order.push(u);

            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    bfs_queue.push_back(v);
                }
            }
        }

        order[comp_start..].reverse();
    }

    Ok(order)
}

fn bfs_level_depth(
    root: usize,
    adj: &[Vec<usize>],
    degrees: &[usize],
    dist: &mut [usize],
    queue: &mut VecDeque<usize>,
) -> (usize, usize) {
    queue.clear();
    let mut touched = Vec::new();

    dist[root] = 0;
    queue.push_back(root);
    touched.push(root);

    let mut max_depth = 0_usize;

    while let Some(u) = queue.pop_front() {
        let d = dist[u];

        if d > max_depth {
            max_depth = d;
        }

        for &v in &adj[u] {
            if dist[v] == usize::MAX {
                dist[v] = d + 1;
                queue.push_back(v);
                touched.push(v);
            }
        }
    }

    // Pick minimum-degree node in the deepest level.
    let mut far_node = root;
    let mut far_deg = usize::MAX;

    for &u in &touched {
        if dist[u] == max_depth && degrees[u] < far_deg {
            far_deg = degrees[u];
            far_node = u;
        }

        dist[u] = usize::MAX;
    }

    (max_depth, far_node)
}

/// Invert a bijection `order` (`order[new_idx] = old_idx`) into `old_to_new`
/// (`old_to_new[old_idx] = new_idx`).
///
/// # Errors
///
/// Returns [`MeshError::InvalidVertexIndex`] if any entry of `order` is `>= order.len()`, or
/// [`MeshError::DuplicateCellVertex`] if `order` repeats an index.
pub fn invert_permutation(order: &[usize]) -> Result<Vec<usize>, MeshError> {
    let n = order.len();
    let mut inv = vec![usize::MAX; n];

    for (new_idx, &old_idx) in order.iter().enumerate() {
        if old_idx >= n {
            return Err(MeshError::InvalidVertexIndex {
                index: old_idx,
                vertex_count: n,
            });
        }

        if inv[old_idx] != usize::MAX {
            return Err(MeshError::DuplicateCellVertex);
        }

        inv[old_idx] = new_idx;
    }

    Ok(inv)
}

/// Symmetrically permute a square [`SparseCsrMatrix`] into `B = P A Pᵀ` where
/// `B[new_r, new_c] = A[order[new_r], order[new_c]]`.
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `matrix` is not square or `order.len() !=
/// matrix.nrows()`, or any permutation validation error from [`invert_permutation`].
pub fn permute_csr_symmetric(
    matrix: &SparseCsrMatrix,
    order: &[usize],
) -> Result<SparseCsrMatrix, MeshError> {
    if matrix.nrows() != matrix.ncols() {
        return Err(MeshError::FieldLengthMismatch {
            expected: matrix.nrows(),
            actual: matrix.ncols(),
        });
    }

    if order.len() != matrix.nrows() {
        return Err(MeshError::FieldLengthMismatch {
            expected: matrix.nrows(),
            actual: order.len(),
        });
    }

    let _ = invert_permutation(order)?;
    matrix.extract_submatrix(order, order)
}

/// Result of [`renumber_mesh_hilbert`]: `(reordered_mesh, vertex_order, cell_order)`.
pub type ReorderedMesh<F> = (Mesh<F>, Vec<usize>, Vec<usize>);

/// Renumber both vertices and cells of an unstructured [`Mesh`] along a 3D Hilbert space-filling
/// curve, returning `(reordered_mesh, vertex_order, cell_order)` where `vertex_order[new_v] =
/// old_v` and `cell_order[new_c] = old_c`.
///
/// # Errors
///
/// Returns any [`MeshError`] encountered during Hilbert key computation or mesh construction.
pub fn renumber_mesh_hilbert<F>(mesh: &Mesh<F>) -> Result<ReorderedMesh<F>, MeshError> {
    let v_pts: Vec<[f64; 3]> = mesh.vertices().iter().map(|&p| point_si(p)).collect();
    let v_order = renumber_hilbert_3d(&v_pts)?;
    let v_inv = invert_permutation(&v_order)?;

    let mut c_pts = Vec::with_capacity(mesh.cell_count());

    for idx in 0..mesh.cell_count() {
        c_pts.push(point_si(mesh.cell_centroid(idx)?));
    }

    let c_order = renumber_hilbert_3d(&c_pts)?;

    let new_vertices = v_order.iter().map(|&old| mesh.vertices()[old]).collect();
    let mut new_cells = Vec::with_capacity(mesh.cell_count());

    for &old_c in &c_order {
        let cell = mesh.cells()[old_c];
        let remapped = match cell.vertices {
            CellVertices::Segment([a, b]) => CellVertices::Segment([v_inv[a], v_inv[b]]),
            CellVertices::Triangle([a, b, c]) => {
                CellVertices::Triangle([v_inv[a], v_inv[b], v_inv[c]])
            }
            CellVertices::Quad([a, b, c, d]) => {
                CellVertices::Quad([v_inv[a], v_inv[b], v_inv[c], v_inv[d]])
            }
            CellVertices::Tetrahedron([a, b, c, d]) => {
                CellVertices::Tetrahedron([v_inv[a], v_inv[b], v_inv[c], v_inv[d]])
            }
            CellVertices::Hexahedron(h) => CellVertices::Hexahedron(h.map(|v| v_inv[v])),
        };
        new_cells.push(Cell::new(remapped, cell.region));
    }

    let mut new_boundary = Vec::with_capacity(mesh.boundary_faces().len());

    for face in mesh.boundary_faces() {
        let remapped = match face.vertices {
            BoundaryVertices::Point(a) => BoundaryVertices::Point(v_inv[a]),
            BoundaryVertices::Edge([a, b]) => BoundaryVertices::Edge([v_inv[a], v_inv[b]]),
            BoundaryVertices::Triangle([a, b, c]) => {
                BoundaryVertices::Triangle([v_inv[a], v_inv[b], v_inv[c]])
            }
            BoundaryVertices::Quad([a, b, c, d]) => {
                BoundaryVertices::Quad([v_inv[a], v_inv[b], v_inv[c], v_inv[d]])
            }
        };
        new_boundary.push(BoundaryFace::new(remapped, face.tag));
    }

    let reordered = Mesh::new(new_vertices, new_cells, new_boundary)?;
    Ok((reordered, v_order, c_order))
}
