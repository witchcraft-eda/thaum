//! Safe portable GEMM fallback for non-native / custom component types.
use crate::{MatrixView, MatrixViewMut};
use core::ops::Mul;
use thaum::Zero;

const KC: usize = 64;
const NC: usize = 64;
const MR: usize = 4;
const NR: usize = 4;

pub(crate) fn multiply<Q: Copy + Mul<T>, T: Copy>(
    left: MatrixView<'_, Q>,
    right: MatrixView<'_, T>,
    output: MatrixViewMut<'_, Q::Output>,
) where
    Q::Output: Copy + Zero,
{
    if output.is_empty() {
        return;
    }
    if left.nrows() < MR || right.ncols() < NR || left.ncols() < 8 {
        basic(left, right, output);
    } else {
        blocked(left, right, output);
    }
}

/// Simple Rust baseline, also used for tiny products. All shapes are already
/// checked by the caller. Empty inner dimensions overwrite C with positive zero.
pub(crate) fn basic<Q: Copy + Mul<T>, T: Copy>(
    left: MatrixView<'_, Q>,
    right: MatrixView<'_, T>,
    mut output: MatrixViewMut<'_, Q::Output>,
) where
    Q::Output: Copy + Zero,
{
    if output.is_empty() {
        return;
    }
    if left.ncols() != 0
        && let (Some(a), Some(b), Some(c)) = (
            left.as_row_major_slice(),
            right.as_row_major_slice(),
            output.as_row_major_slice_mut(),
        )
    {
        for (a, c) in a
            .chunks_exact(left.ncols())
            .zip(c.chunks_exact_mut(right.ncols()))
        {
            c.fill(Q::Output::zero());
            for (&a, b) in a.iter().zip(b.chunks_exact(right.ncols())) {
                for (c, &b) in c.iter_mut().zip(b) {
                    *c = *c + a * b;
                }
            }
        }
    } else {
        for r in 0..left.nrows() {
            for c in 0..right.ncols() {
                let mut sum = Q::Output::zero();
                for k in 0..left.ncols() {
                    sum = sum + left[(r, k)] * right[(k, c)];
                }
                output[(r, c)] = sum;
            }
        }
    }
}

/// Safe, allocation-free register-tiled and cache-blocked fallback GEMM for arbitrary
/// custom quantity products (no `unsafe`, no `MaybeUninit`, no heap allocations).
#[inline(never)]
pub(crate) fn blocked<Q: Copy + Mul<T>, T: Copy>(
    left: MatrixView<'_, Q>,
    right: MatrixView<'_, T>,
    mut output: MatrixViewMut<'_, Q::Output>,
) where
    Q::Output: Copy + Zero,
{
    if left.is_empty() || right.is_empty() {
        basic(left, right, output);
        return;
    }

    let m = left.nrows();
    let k_total = left.ncols();
    let n = right.ncols();

    for jc in (0..n).step_by(NC) {
        let nc = NC.min(n - jc);
        for pc in (0..k_total).step_by(KC) {
            let kc = KC.min(k_total - pc);
            let p_end = pc + kc;
            for ic in (0..m).step_by(MR) {
                let mc = MR.min(m - ic);
                for jr in (0..nc).step_by(NR) {
                    let col0 = jc + jr;
                    let nr = NR.min(nc - jr);
                    let mut c = [[Q::Output::zero(); NR]; MR];
                    if pc != 0 {
                        for (r, row) in c.iter_mut().enumerate().take(mc) {
                            for (col, slot) in row.iter_mut().enumerate().take(nr) {
                                *slot = output[(ic + r, col0 + col)];
                            }
                        }
                    }

                    if mc == MR && nr == NR {
                        for p in pc..p_end {
                            let b0 = right[(p, col0)];
                            let b1 = right[(p, col0 + 1)];
                            let b2 = right[(p, col0 + 2)];
                            let b3 = right[(p, col0 + 3)];
                            for (r, row) in c.iter_mut().enumerate() {
                                let a = left[(ic + r, p)];
                                row[0] = row[0] + a * b0;
                                row[1] = row[1] + a * b1;
                                row[2] = row[2] + a * b2;
                                row[3] = row[3] + a * b3;
                            }
                        }
                    } else {
                        for p in pc..p_end {
                            for (r, row) in c.iter_mut().enumerate().take(mc) {
                                let a = left[(ic + r, p)];
                                for (col, slot) in row.iter_mut().enumerate().take(nr) {
                                    *slot = *slot + a * right[(p, col0 + col)];
                                }
                            }
                        }
                    }

                    for (r, row) in c.iter().enumerate().take(mc) {
                        for (col, &val) in row.iter().enumerate().take(nr) {
                            output[(ic + r, col0 + col)] = val;
                        }
                    }
                }
            }
        }
    }
}
