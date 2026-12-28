//! 3D Hilbert space-filling curve and deterministic BRIO spatial insertion ordering.

use alloc::vec::Vec;

use thaum::Float;

#[inline]
pub(super) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);

    z ^ (z >> 31)
}

/// Compute a 63-bit 3D Hilbert space-filling curve index for 21-bit coordinates `(x, y, z)`
/// using Skilling's (2004) Gray-code inverse transform.
pub(super) fn hilbert3d_key(x: u32, y: u32, z: u32) -> u64 {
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
pub(super) fn brio_hilbert3d_order(
    pts: &[[f64; 3]],
    min_c: [f64; 3],
    max_c: [f64; 3],
) -> Vec<usize> {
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
