//! Pure-Rust compressed sparse row (CSR) linear algebra, COO triplet assembly, Dirichlet
//! elimination, Jacobi / SSOR / IC(0) preconditioned Conjugate Gradient, Householder–QL dense
//! symmetric / generalized SPD eigensolvers, and sparse preconditioned LOBPCG for finite-element
//! discretizations.
//!
//! All routines are `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]`, using cross-ISA
//! `thaum` scalar math traits (`Elementary`, `Float`, `Magnitude`) so finite-element
//! assembly, solves, and eigenmode extraction behave identically across platforms.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use thaum::{Elementary, Float, Magnitude};

use crate::mesh::MeshError;

/// Fallback cyclic Jacobi sweep cap if implicit tridiagonal QL ever stalls on a pathological
/// block.
const DEFAULT_JACOBI_SWEEPS: usize = 128;

/// Maximum implicit QL iterations permitted per eigenvalue before falling back to Jacobi.
const MAX_TQL2_ITERS_PER_EVAL: usize = 64;

/// Maximum number of geometric diagonal-shift attempts in [`SpdPreconditioner::Ic0`].
const MAX_IC0_SHIFT_ATTEMPTS: usize = 20;

/// Threshold above which `diff / (2 * a_pq)` switches to its asymptotic expansion `a_pq / diff`
/// to prevent intermediate overflow in Jacobi Givens rotations.
const JACOBI_ASYMPTOTIC_RATIO: f64 = 1e150;

/// Relative Cholesky diagonal pivot tolerance catching rank-deficient matrices up to floating-point
/// rounding noise while remaining scale-invariant across physical SI magnitudes.
const CHOLESKY_PIVOT_REL_TOL: f64 = 8.0 * f64::EPSILON;

/// Threshold below which squared norms fall back to scaled [`vec_norm2`] to avoid underflow.
const NORM_SQ_SAFE_MIN: f64 = 1e-280;

/// Threshold above which squared norms fall back to scaled [`vec_norm2`] to avoid overflow.
const NORM_SQ_SAFE_MAX: f64 = 1e280;

/// Compressed Sparse Row (CSR) double-precision matrix with strictly ascending column indices
/// within every row and finite stored values.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SparseCsrMatrix {
    nrows: usize,
    ncols: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
}

impl SparseCsrMatrix {
    /// Construct a CSR matrix from `(row, col, value)` triplets.
    ///
    /// Duplicate `(row, col)` entries are summed and column indices within each row are sorted
    /// strictly ascending.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if any triplet value or summed duplicate entry
    /// is `NaN` or infinite, or [`MeshError::InvalidVertexIndex`] if any row index is `>= nrows`
    /// or any column index is `>= ncols`.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        triplets: impl IntoIterator<Item = (usize, usize, f64)>,
    ) -> Result<Self, MeshError> {
        let owned: Vec<(usize, usize, f64)> = triplets.into_iter().collect();

        Self::from_triplets_vec(nrows, ncols, owned)
    }

    /// Construct a CSR matrix directly from an owned triplet buffer without duplicating `triplets`
    /// or over-allocating `col_idx`/`values`.
    ///
    /// Uses in-place American-flag row bucketing followed by an in-place per-row sort/merge pass
    /// to determine the exact deduplicated `nnz` before allocating the final CSR arrays.
    fn from_triplets_vec(
        nrows: usize,
        ncols: usize,
        mut triplets: Vec<(usize, usize, f64)>,
    ) -> Result<Self, MeshError> {
        let mut row_counts = vec![0_usize; nrows];

        for &(row, col, val) in &triplets {
            if !val.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            if row >= nrows {
                return Err(MeshError::InvalidVertexIndex {
                    index: row,
                    vertex_count: nrows,
                });
            }

            if col >= ncols {
                return Err(MeshError::InvalidVertexIndex {
                    index: col,
                    vertex_count: ncols,
                });
            }

            row_counts[row] += 1;
        }

        if triplets.is_empty() {
            return Ok(Self::zeros(nrows, ncols));
        }

        let mut offsets = vec![0_usize; nrows + 1];

        for r in 0..nrows {
            offsets[r + 1] = offsets[r] + row_counts[r];
        }

        // In-place counting sort by row index (O(T) swaps, O(nrows) auxiliary memory).
        let mut cursor = offsets[..nrows].to_vec();

        for r in 0..nrows {
            let row_end = offsets[r + 1];

            while cursor[r] < row_end {
                let pos = cursor[r];
                let target_row = triplets[pos].0;

                if target_row == r {
                    cursor[r] += 1;
                } else {
                    let dst = cursor[target_row];
                    cursor[target_row] += 1;
                    triplets.swap(pos, dst);
                }
            }
        }

        drop(cursor);
        drop(row_counts);

        // Pass 1: sort each row in-place by column, sum duplicates in-place, and count exact nnz.
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        row_ptr.push(0);

        let mut total_nnz = 0_usize;

        for r in 0..nrows {
            let start = offsets[r];
            let end = offsets[r + 1];
            let slice = &mut triplets[start..end];

            if !slice.is_empty() {
                slice.sort_unstable_by_key(|&(_, col, _)| col);

                let mut write = 0_usize;

                for read in 1..slice.len() {
                    if slice[read].1 == slice[write].1 {
                        slice[write].2 += slice[read].2;

                        if !slice[write].2.is_finite() {
                            return Err(MeshError::NonFiniteCoordinate);
                        }
                    } else {
                        write += 1;
                        slice[write] = slice[read];
                    }
                }

                total_nnz += write + 1;
            }

            row_ptr.push(total_nnz);
        }

        // Pass 2: allocate exact-sized CSR arrays and copy deduplicated prefixes.
        let mut col_idx = Vec::with_capacity(total_nnz);
        let mut values = Vec::with_capacity(total_nnz);

        for r in 0..nrows {
            let row_len = row_ptr[r + 1] - row_ptr[r];
            let start = offsets[r];

            for &(_, col, val) in &triplets[start..start + row_len] {
                col_idx.push(col);
                values.push(val);
            }
        }

        Ok(Self {
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Construct an all-zero `nrows × ncols` sparse matrix with no stored entries.
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            row_ptr: vec![0; nrows + 1],
            col_idx: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Construct an `n × n` sparse identity matrix.
    pub fn identity(n: usize) -> Self {
        Self {
            nrows: n,
            ncols: n,
            row_ptr: (0..=n).collect(),
            col_idx: (0..n).collect(),
            values: vec![1.0; n],
        }
    }

    /// Number of rows in the matrix.
    #[inline]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns in the matrix.
    #[inline]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of stored nonzero entries in CSR representation.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Borrow the CSR row-pointer array of length `nrows() + 1`.
    #[inline]
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }

    /// Borrow the CSR column-index array of length `nnz()`.
    #[inline]
    pub fn col_idx(&self) -> &[usize] {
        &self.col_idx
    }

    /// Borrow the CSR nonzero-value array of length `nnz()`.
    #[inline]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Iterate over `(col, value)` entries in row `row` in strictly ascending column order.
    ///
    /// Returns an empty iterator if `row >= self.nrows()`.
    pub fn row_entries(&self, row: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let (cols, vals) = if row < self.nrows {
            let start = self.row_ptr[row];
            let end = self.row_ptr[row + 1];
            (&self.col_idx[start..end], &self.values[start..end])
        } else {
            (&[][..], &[][..])
        };

        cols.iter().copied().zip(vals.iter().copied())
    }

    /// Lookup entry `(row, col)` via binary search within the row, returning `0.0` if absent or
    /// out of range.
    pub fn get(&self, row: usize, col: usize) -> f64 {
        if row >= self.nrows || col >= self.ncols {
            return 0.0;
        }

        let start = self.row_ptr[row];
        let end = self.row_ptr[row + 1];

        match self.col_idx[start..end].binary_search(&col) {
            Ok(offset) => self.values[start + offset],
            Err(_) => 0.0,
        }
    }

    /// Extract the main diagonal vector of length `min(nrows, ncols)` in a single `O(nnz)` scan.
    pub fn diagonal(&self) -> Vec<f64> {
        let n = self.nrows.min(self.ncols);
        let mut diag = vec![0.0_f64; n];

        for (r, slot) in diag.iter_mut().enumerate() {
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];

            for p in start..end {
                let col = self.col_idx[p];

                if col == r {
                    *slot = self.values[p];
                    break;
                }

                if col > r {
                    break;
                }
            }
        }

        diag
    }

    /// Return a new CSR matrix retaining only entries with `|v| > tol`.
    ///
    /// Entries satisfying `|v| <= tol` are dropped. If `tol` is `NaN`, no entries are dropped.
    pub fn prune_zeros(&self, tol: f64) -> Self {
        if tol.is_nan() {
            return self.clone();
        }

        let mut row_ptr = Vec::with_capacity(self.nrows + 1);
        row_ptr.push(0);

        let mut col_idx = Vec::with_capacity(self.values.len());
        let mut values = Vec::with_capacity(self.values.len());

        for r in 0..self.nrows {
            for (col, val) in self.row_entries(r) {
                if Magnitude::abs(val) > tol {
                    col_idx.push(col);
                    values.push(val);
                }
            }

            row_ptr.push(col_idx.len());
        }

        col_idx.shrink_to_fit();
        values.shrink_to_fit();

        Self {
            nrows: self.nrows,
            ncols: self.ncols,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Largest absolute stored entry `max |A_ij|`, or `0.0` if the matrix has no stored entries.
    pub fn max_abs_entry(&self) -> f64 {
        self.values
            .iter()
            .fold(0.0_f64, |acc, &v| Float::max(acc, Magnitude::abs(v)))
    }

    /// Overflow- and underflow-safe Frobenius norm `(∑_{i,j} A_ij²)^{1/2}`.
    pub fn frobenius_norm(&self) -> f64 {
        let scale = self.max_abs_entry();

        if scale == 0.0 {
            return 0.0;
        }

        let mut sum_sq = 0.0_f64;

        for &v in &self.values {
            let scaled = v / scale;
            sum_sq += scaled * scaled;
        }

        scale * Elementary::sqrt(sum_sq)
    }

    /// Compute the matrix-vector product `y = A x`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `x.len() != self.ncols()`, or
    /// [`MeshError::NonFiniteCoordinate`] if any entry of `x` or the resulting vector is
    /// non-finite.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>, MeshError> {
        if x.len() != self.ncols {
            return Err(MeshError::FieldLengthMismatch {
                expected: self.ncols,
                actual: x.len(),
            });
        }

        if x.iter().any(|v| !v.is_finite()) {
            return Err(MeshError::NonFiniteCoordinate);
        }

        let mut out = vec![0.0_f64; self.nrows];
        matvec_into(self, x, &mut out);

        if out.iter().any(|v| !v.is_finite()) {
            return Err(MeshError::NonFiniteCoordinate);
        }

        Ok(out)
    }

    /// Compute the transposed matrix-vector product `x = Aᵀ y`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `y.len() != self.nrows()`, or
    /// [`MeshError::NonFiniteCoordinate`] if any entry of `y` or the resulting vector is
    /// non-finite.
    pub fn matvec_transpose(&self, y: &[f64]) -> Result<Vec<f64>, MeshError> {
        if y.len() != self.nrows {
            return Err(MeshError::FieldLengthMismatch {
                expected: self.nrows,
                actual: y.len(),
            });
        }

        if y.iter().any(|v| !v.is_finite()) {
            return Err(MeshError::NonFiniteCoordinate);
        }

        let mut out = vec![0.0_f64; self.ncols];

        for (row, &yr) in y.iter().enumerate() {
            if yr == 0.0 {
                continue;
            }

            for (col, val) in self.row_entries(row) {
                out[col] += val * yr;
            }
        }

        if out.iter().any(|v| !v.is_finite()) {
            return Err(MeshError::NonFiniteCoordinate);
        }

        Ok(out)
    }

    /// Compute the exact CSR transpose `Aᵀ` in linear time with strictly ascending column indices.
    pub fn transpose(&self) -> Self {
        let nnz = self.values.len();
        let mut row_ptr = vec![0_usize; self.ncols + 1];

        for &col in &self.col_idx {
            row_ptr[col + 1] += 1;
        }

        for col in 0..self.ncols {
            row_ptr[col + 1] += row_ptr[col];
        }

        let mut next = row_ptr[..self.ncols].to_vec();
        let mut col_idx = vec![0_usize; nnz];
        let mut values = vec![0.0_f64; nnz];

        for row in 0..self.nrows {
            for (col, val) in self.row_entries(row) {
                let dst = next[col];
                col_idx[dst] = row;
                values[dst] = val;
                next[col] = dst + 1;
            }
        }

        Self {
            nrows: self.ncols,
            ncols: self.nrows,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Compute the exact sparse-sparse matrix product `C = A B` using Gustavson's row-wise
    /// sparse accumulator, dropping exact zero cancellations and sorting columns strictly
    /// ascending in every row.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `self.ncols() != rhs.nrows()`, or
    /// [`MeshError::NonFiniteCoordinate`] if any accumulated product entry overflows to a
    /// non-finite value.
    pub fn matmat(&self, rhs: &Self) -> Result<Self, MeshError> {
        if self.ncols != rhs.nrows {
            return Err(MeshError::FieldLengthMismatch {
                expected: self.ncols,
                actual: rhs.nrows,
            });
        }

        let out_nrows = self.nrows;
        let out_ncols = rhs.ncols;

        let mut row_ptr = Vec::with_capacity(out_nrows + 1);
        row_ptr.push(0);

        let mut col_idx = Vec::new();
        let mut values = Vec::new();

        let mut marker = vec![usize::MAX; out_ncols];
        let mut acc = vec![0.0_f64; out_ncols];
        let mut row_cols = Vec::new();

        for i in 0..out_nrows {
            row_cols.clear();

            for (k, a_ik) in self.row_entries(i) {
                if a_ik == 0.0 {
                    continue;
                }

                for (j, b_kj) in rhs.row_entries(k) {
                    if b_kj == 0.0 {
                        continue;
                    }

                    if marker[j] != i {
                        marker[j] = i;
                        acc[j] = a_ik * b_kj;
                        row_cols.push(j);
                    } else {
                        acc[j] += a_ik * b_kj;
                    }
                }
            }

            row_cols.sort_unstable();

            for &j in &row_cols {
                let val = acc[j];

                if !val.is_finite() {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                if val != 0.0 {
                    col_idx.push(j);
                    values.push(val);
                }
            }

            row_ptr.push(col_idx.len());
        }

        Ok(Self {
            nrows: out_nrows,
            ncols: out_ncols,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Compute the linear combination `alpha * self + beta * rhs`, dropping exact zero entries.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if `alpha`, `beta`, or any combined entry is
    /// non-finite, or [`MeshError::FieldLengthMismatch`] if the two matrices have different row or
    /// column counts.
    pub fn add_scaled(&self, alpha: f64, rhs: &Self, beta: f64) -> Result<Self, MeshError> {
        if !alpha.is_finite() || !beta.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if self.nrows != rhs.nrows {
            return Err(MeshError::FieldLengthMismatch {
                expected: self.nrows,
                actual: rhs.nrows,
            });
        }

        if self.ncols != rhs.ncols {
            return Err(MeshError::FieldLengthMismatch {
                expected: self.ncols,
                actual: rhs.ncols,
            });
        }

        let mut row_ptr = Vec::with_capacity(self.nrows + 1);
        row_ptr.push(0);

        let mut col_idx = Vec::with_capacity(self.nnz().max(rhs.nnz()));
        let mut values = Vec::with_capacity(self.nnz().max(rhs.nnz()));

        for r in 0..self.nrows {
            let a_start = self.row_ptr[r];
            let a_end = self.row_ptr[r + 1];
            let a_cols = &self.col_idx[a_start..a_end];
            let a_vals = &self.values[a_start..a_end];

            let b_start = rhs.row_ptr[r];
            let b_end = rhs.row_ptr[r + 1];
            let b_cols = &rhs.col_idx[b_start..b_end];
            let b_vals = &rhs.values[b_start..b_end];

            let mut ia = 0_usize;
            let mut ib = 0_usize;

            while ia < a_cols.len() && ib < b_cols.len() {
                let (col, val) = match a_cols[ia].cmp(&b_cols[ib]) {
                    Ordering::Less => {
                        let out = (a_cols[ia], alpha * a_vals[ia]);
                        ia += 1;
                        out
                    }
                    Ordering::Greater => {
                        let out = (b_cols[ib], beta * b_vals[ib]);
                        ib += 1;
                        out
                    }
                    Ordering::Equal => {
                        let out = (a_cols[ia], alpha * a_vals[ia] + beta * b_vals[ib]);
                        ia += 1;
                        ib += 1;
                        out
                    }
                };

                if !val.is_finite() {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                if val != 0.0 {
                    col_idx.push(col);
                    values.push(val);
                }
            }

            while ia < a_cols.len() {
                let val = alpha * a_vals[ia];

                if !val.is_finite() {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                if val != 0.0 {
                    col_idx.push(a_cols[ia]);
                    values.push(val);
                }

                ia += 1;
            }

            while ib < b_cols.len() {
                let val = beta * b_vals[ib];

                if !val.is_finite() {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                if val != 0.0 {
                    col_idx.push(b_cols[ib]);
                    values.push(val);
                }

                ib += 1;
            }

            row_ptr.push(col_idx.len());
        }

        Ok(Self {
            nrows: self.nrows,
            ncols: self.ncols,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Enforce homogeneous Dirichlet conditions (`u[d] = 0`) symmetrically on a square linear
    /// system `A u = rhs`.
    ///
    /// For every constrained DOF `d` in `dirichlet_dofs`, row `d` and column `d` are cleared of
    /// off-diagonal entries, diagonal `(d, d)` is set to `1.0`, and `rhs[d]` is set to `0.0`.
    /// Symmetry and positive definiteness on the constrained subspace are preserved.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if the matrix is not square or `rhs.len() !=
    /// self.nrows()`, [`MeshError::NonFiniteCoordinate`] if `rhs` contains a non-finite entry, or
    /// [`MeshError::InvalidVertexIndex`] if any index in `dirichlet_dofs` is `>= self.nrows()`.
    pub fn apply_homogeneous_dirichlet(
        &self,
        rhs: &mut [f64],
        dirichlet_dofs: &[usize],
    ) -> Result<Self, MeshError> {
        if self.nrows != self.ncols {
            return Err(MeshError::FieldLengthMismatch {
                expected: self.nrows,
                actual: self.ncols,
            });
        }

        let n = self.nrows;

        if rhs.len() != n {
            return Err(MeshError::FieldLengthMismatch {
                expected: n,
                actual: rhs.len(),
            });
        }

        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(MeshError::NonFiniteCoordinate);
        }

        let mut is_dirichlet = vec![false; n];

        for &dof in dirichlet_dofs {
            if dof >= n {
                return Err(MeshError::InvalidVertexIndex {
                    index: dof,
                    vertex_count: n,
                });
            }

            is_dirichlet[dof] = true;
        }

        for &dof in dirichlet_dofs {
            rhs[dof] = 0.0;
        }

        let mut row_ptr = Vec::with_capacity(n + 1);
        row_ptr.push(0);

        let mut col_idx = Vec::with_capacity(self.values.len());
        let mut values = Vec::with_capacity(self.values.len());

        for (r, &constrained) in is_dirichlet.iter().enumerate() {
            if constrained {
                col_idx.push(r);
                values.push(1.0);
            } else {
                for (c, val) in self.row_entries(r) {
                    if !is_dirichlet[c] {
                        col_idx.push(c);
                        values.push(val);
                    }
                }
            }

            row_ptr.push(col_idx.len());
        }

        col_idx.shrink_to_fit();
        values.shrink_to_fit();

        Ok(Self {
            nrows: n,
            ncols: n,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Extract the submatrix `B` with `B[i, j] = self[free_rows[i], free_cols[j]]`.
    ///
    /// Supports arbitrary ordering of `free_rows` and `free_cols`, preserving strictly ascending
    /// column order in every row of the returned CSR matrix.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidVertexIndex`] if any index in `free_rows` is `>= self.nrows()`
    /// or any index in `free_cols` is `>= self.ncols()`.
    pub fn extract_submatrix(
        &self,
        free_rows: &[usize],
        free_cols: &[usize],
    ) -> Result<Self, MeshError> {
        for &r in free_rows {
            if r >= self.nrows {
                return Err(MeshError::InvalidVertexIndex {
                    index: r,
                    vertex_count: self.nrows,
                });
            }
        }

        for &c in free_cols {
            if c >= self.ncols {
                return Err(MeshError::InvalidVertexIndex {
                    index: c,
                    vertex_count: self.ncols,
                });
            }
        }

        let out_nrows = free_rows.len();
        let out_ncols = free_cols.len();

        let mut col_map = vec![usize::MAX; self.ncols];
        let mut has_dup_cols = false;

        for (new_c, &orig_c) in free_cols.iter().enumerate() {
            if col_map[orig_c] != usize::MAX {
                has_dup_cols = true;
                break;
            }

            col_map[orig_c] = new_c;
        }

        let mut row_ptr = Vec::with_capacity(out_nrows + 1);
        row_ptr.push(0);

        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        let mut row_buf: Vec<(usize, f64)> = Vec::new();

        if !has_dup_cols {
            let cols_ascending = free_cols.windows(2).all(|w| w[0] < w[1]);

            for &orig_r in free_rows {
                if cols_ascending {
                    for (orig_c, val) in self.row_entries(orig_r) {
                        let mapped = col_map[orig_c];

                        if mapped != usize::MAX {
                            col_idx.push(mapped);
                            values.push(val);
                        }
                    }
                } else {
                    row_buf.clear();

                    for (orig_c, val) in self.row_entries(orig_r) {
                        let mapped = col_map[orig_c];

                        if mapped != usize::MAX {
                            row_buf.push((mapped, val));
                        }
                    }

                    row_buf.sort_unstable_by_key(|&(c, _)| c);

                    for &(c, val) in &row_buf {
                        col_idx.push(c);
                        values.push(val);
                    }
                }

                row_ptr.push(col_idx.len());
            }
        } else {
            let mut multi_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

            for (new_c, &orig_c) in free_cols.iter().enumerate() {
                multi_map.entry(orig_c).or_default().push(new_c);
            }

            for &orig_r in free_rows {
                row_buf.clear();

                for (orig_c, val) in self.row_entries(orig_r) {
                    if let Some(targets) = multi_map.get(&orig_c) {
                        for &new_c in targets {
                            row_buf.push((new_c, val));
                        }
                    }
                }

                row_buf.sort_unstable_by_key(|&(c, _)| c);

                for &(c, val) in &row_buf {
                    col_idx.push(c);
                    values.push(val);
                }

                row_ptr.push(col_idx.len());
            }
        }

        Ok(Self {
            nrows: out_nrows,
            ncols: out_ncols,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Convert this sparse matrix into a dense row-major `nrows × ncols` nested `Vec`.
    pub fn to_dense(&self) -> Vec<Vec<f64>> {
        let mut dense = vec![vec![0.0_f64; self.ncols]; self.nrows];

        for (r, dense_row) in dense.iter_mut().enumerate() {
            for (c, val) in self.row_entries(r) {
                dense_row[c] = val;
            }
        }

        dense
    }
}

/// Coordinate-list (COO) triplet accumulator for finite-element sparse matrix assembly.
#[derive(Clone, Debug)]
pub struct CooBuilder {
    nrows: usize,
    ncols: usize,
    triplets: Vec<(usize, usize, f64)>,
}

impl CooBuilder {
    /// Create an empty COO builder for an `nrows × ncols` matrix.
    pub fn new(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            triplets: Vec::new(),
        }
    }

    /// Create an empty COO builder pre-allocating storage for `cap` triplets.
    pub fn with_capacity(nrows: usize, ncols: usize, cap: usize) -> Self {
        Self {
            nrows,
            ncols,
            triplets: Vec::with_capacity(cap),
        }
    }

    /// Append a single `(row, col, val)` contribution to the COO list.
    #[inline]
    pub fn add(&mut self, row: usize, col: usize, val: f64) {
        self.triplets.push((row, col, val));
    }

    /// Accumulate a dense row-major `dofs.len() × dofs.len()` element matrix into global COO
    /// triplets.
    ///
    /// # Panics
    ///
    /// Panics if `local_row_major.len() != dofs.len() * dofs.len()`.
    pub fn add_local_matrix(&mut self, dofs: &[usize], local_row_major: &[f64]) {
        let n = dofs.len();
        let expected = n
            .checked_mul(n)
            .expect("local element matrix size overflow");

        assert_eq!(
            local_row_major.len(),
            expected,
            "local_row_major length must equal dofs.len() * dofs.len()"
        );

        self.triplets.reserve(expected);

        for (i, &row) in dofs.iter().enumerate() {
            let row_offset = i * n;

            for (j, &col) in dofs.iter().enumerate() {
                self.triplets
                    .push((row, col, local_row_major[row_offset + j]));
            }
        }
    }

    /// Finalize accumulated triplets into a validated [`SparseCsrMatrix`], summing duplicate
    /// `(row, col)` entries.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if any accumulated or summed value is
    /// non-finite, or [`MeshError::InvalidVertexIndex`] if any row or column index is out of
    /// bounds.
    pub fn build(self) -> Result<SparseCsrMatrix, MeshError> {
        SparseCsrMatrix::from_triplets_vec(self.nrows, self.ncols, self.triplets)
    }
}

/// Symmetric positive-definite preconditioner for [`solve_spd_pcg`] and
/// [`solve_generalized_spd_lobpcg`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SpdPreconditioner {
    /// Diagonal (Jacobi) scaling `M = diag(A)`.
    Jacobi,
    /// Symmetric Successive Over-Relaxation (`SSOR`) operating directly on the CSR matrix with
    /// relaxation parameter `0 < omega < 2`:
    /// `M⁻¹ = (D + ω Lᵀ)⁻¹ D (D + ω L)⁻¹`.
    Ssor {
        /// Relaxation factor in the open interval `(0.0, 2.0)` (typically `1.0`–`1.5`).
        omega: f64,
    },
    /// Zero-fill Incomplete Cholesky `IC(0)` factorization `A ≈ L Lᵀ` preserving the lower
    /// sparsity pattern of `A`, with automatic diagonal-shift stabilization for non-M-matrices.
    Ic0,
}

/// Convergence report returned by [`solve_spd_cg`] and [`solve_spd_pcg`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CgReport {
    /// Number of Conjugate Gradient iterations executed.
    pub iterations: usize,
    /// Final Euclidean residual norm `‖b - A x‖₂`.
    pub residual_norm: f64,
    /// Whether the true residual met the requested relative tolerance.
    pub converged: bool,
}

/// Configuration options for the sparse preconditioned LOBPCG generalized eigensolver
/// ([`solve_generalized_spd_lobpcg`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LobpcgOptions {
    /// Number of lowest generalized eigenpairs `(λ, x)` to extract (`0 <= num_eigenpairs <= n`).
    pub num_eigenpairs: usize,
    /// Scale-invariant relative residual tolerance enforced on the requested `num_eigenpairs`.
    pub tol: f64,
    /// Maximum number of LOBPCG block iterations.
    pub max_iters: usize,
    /// Optional symmetric positive-definite preconditioner applied to block residuals `W = M⁻¹ R`.
    pub preconditioner: Option<SpdPreconditioner>,
    /// Extra guard vectors appended to the working block size (`m = min(n, num_eigenpairs +
    /// extra_block_size)`) to accelerate convergence across clustered or degenerate eigenvalues.
    pub extra_block_size: usize,
}

impl LobpcgOptions {
    /// Create sensible default LOBPCG options requesting the lowest `num_eigenpairs` modes.
    pub const fn new(num_eigenpairs: usize) -> Self {
        Self {
            num_eigenpairs,
            tol: 1e-11,
            max_iters: 500,
            preconditioner: None,
            extra_block_size: 2,
        }
    }
}

/// Convergence diagnostics returned by [`solve_generalized_spd_lobpcg`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LobpcgReport {
    /// Number of LOBPCG block iterations executed.
    pub iterations: usize,
    /// Final true Euclidean residual norms `‖A xᵢ - λᵢ B xᵢ‖₂` for each returned eigenpair.
    pub residual_norms: Vec<f64>,
    /// Maximum relative residual across all returned eigenpairs.
    pub max_relative_residual: f64,
    /// Whether every requested eigenpair satisfied `relative_residual <= options.tol`.
    pub converged: bool,
}

/// Pre-factored SPD preconditioner ready for fast `O(nnz)` application inside PCG and LOBPCG.
enum PreparedPreconditioner<'a> {
    Jacobi {
        inv_diag: Vec<f64>,
    },
    Ssor {
        a: &'a SparseCsrMatrix,
        diag_pos: Vec<usize>,
        inv_diag: Vec<f64>,
        omega: f64,
    },
    Ic0 {
        l_row_ptr: Vec<usize>,
        l_col_idx: Vec<usize>,
        l_values: Vec<f64>,
        inv_l_diag: Vec<f64>,
    },
}

impl<'a> PreparedPreconditioner<'a> {
    fn build(a: &'a SparseCsrMatrix, kind: SpdPreconditioner) -> Result<Self, MeshError> {
        if let SpdPreconditioner::Ssor { omega } = kind {
            if !omega.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            if omega <= 0.0 || omega >= 2.0 {
                return Err(MeshError::NonPositiveSpacing);
            }
        }

        let (diag_pos, diag) = extract_positive_diagonal_positions(a)?;
        let inv_diag: Vec<f64> = diag.iter().map(|&d| 1.0 / d).collect();

        match kind {
            SpdPreconditioner::Jacobi => Ok(Self::Jacobi { inv_diag }),
            SpdPreconditioner::Ssor { omega } => Ok(Self::Ssor {
                a,
                diag_pos,
                inv_diag,
                omega,
            }),
            SpdPreconditioner::Ic0 => Ok(build_ic0_factor(a, &diag_pos, &diag, inv_diag)),
        }
    }

    /// Compute `z = M⁻¹ r` and return the fused inner product `rᵀ z`.
    fn apply_and_dot(&self, r: &[f64], z: &mut [f64]) -> f64 {
        match self {
            Self::Jacobi { inv_diag } => {
                let mut rz = 0.0_f64;

                for ((zi, &inv_d), &ri) in z.iter_mut().zip(inv_diag.iter()).zip(r.iter()) {
                    let val = inv_d * ri;
                    *zi = val;
                    rz += ri * val;
                }

                rz
            }
            Self::Ssor {
                a,
                diag_pos,
                inv_diag,
                omega,
            } => {
                let n = a.nrows();
                let row_ptr = a.row_ptr();
                let col_idx = a.col_idx();
                let values = a.values();
                let w = *omega;

                // Forward solve: (D + omega * L) y = r.
                for i in 0..n {
                    let start = row_ptr[i];
                    let d_pos = diag_pos[i];
                    let mut sum = r[i];

                    for p in start..d_pos {
                        sum -= w * values[p] * z[col_idx[p]];
                    }

                    z[i] = sum * inv_diag[i];
                }

                // Backward solve: (I + omega * D⁻¹ U) z = y, fusing rᵀ z.
                let mut rz = 0.0_f64;

                for i in (0..n).rev() {
                    let d_pos = diag_pos[i];
                    let end = row_ptr[i + 1];
                    let mut sum = 0.0_f64;

                    for p in (d_pos + 1)..end {
                        sum += values[p] * z[col_idx[p]];
                    }

                    let zi = z[i] - w * sum * inv_diag[i];
                    z[i] = zi;
                    rz += r[i] * zi;
                }

                rz
            }
            Self::Ic0 {
                l_row_ptr,
                l_col_idx,
                l_values,
                inv_l_diag,
            } => {
                let n = inv_l_diag.len();

                // Forward solve: L y = r.
                for i in 0..n {
                    let start = l_row_ptr[i];
                    let diag_idx = l_row_ptr[i + 1] - 1;
                    let mut sum = r[i];

                    for p in start..diag_idx {
                        sum -= l_values[p] * z[l_col_idx[p]];
                    }

                    z[i] = sum * inv_l_diag[i];
                }

                // Column-oriented SAXPY backward solve: Lᵀ z = y, fusing rᵀ z.
                let mut rz = 0.0_f64;

                for i in (0..n).rev() {
                    let start = l_row_ptr[i];
                    let diag_idx = l_row_ptr[i + 1] - 1;
                    let zi = z[i] * inv_l_diag[i];
                    z[i] = zi;
                    rz += r[i] * zi;

                    for p in start..diag_idx {
                        z[l_col_idx[p]] -= l_values[p] * zi;
                    }
                }

                rz
            }
        }
    }
}

/// Extract the CSR index and positive value of every main-diagonal entry in a single `O(nnz)` scan.
fn extract_positive_diagonal_positions(
    a: &SparseCsrMatrix,
) -> Result<(Vec<usize>, Vec<f64>), MeshError> {
    let n = a.nrows();
    let row_ptr = a.row_ptr();
    let col_idx = a.col_idx();
    let values = a.values();

    let mut diag_pos = Vec::with_capacity(n);
    let mut diag = Vec::with_capacity(n);

    for r in 0..n {
        let start = row_ptr[r];
        let end = row_ptr[r + 1];
        let mut found = None;

        for (offset, &col) in col_idx[start..end].iter().enumerate() {
            if col == r {
                found = Some(start + offset);
                break;
            }

            if col > r {
                break;
            }
        }

        let Some(p) = found else {
            return Err(MeshError::DegenerateCell { cell_index: r });
        };

        let d = values[p];

        if !d.is_finite() || d <= 0.0 {
            return Err(MeshError::DegenerateCell { cell_index: r });
        }

        diag_pos.push(p);
        diag.push(d);
    }

    Ok((diag_pos, diag))
}

/// Factor the lower triangle of `a` with zero-fill Incomplete Cholesky `IC(0)`, retrying with
/// geometric diagonal shifts if a non-M-matrix pivot becomes non-positive and falling back to
/// Jacobi scaling if no shifted factorization succeeds.
fn build_ic0_factor<'a>(
    a: &'a SparseCsrMatrix,
    diag_pos: &[usize],
    diag: &[f64],
    inv_diag_fallback: Vec<f64>,
) -> PreparedPreconditioner<'a> {
    let n = a.nrows();
    let row_ptr = a.row_ptr();
    let col_idx = a.col_idx();
    let values = a.values();

    let mut l_row_ptr = Vec::with_capacity(n + 1);
    l_row_ptr.push(0);

    let mut nnz_lower = 0_usize;

    for r in 0..n {
        nnz_lower += diag_pos[r] - row_ptr[r] + 1;
        l_row_ptr.push(nnz_lower);
    }

    let mut l_col_idx = Vec::with_capacity(nnz_lower);
    let mut a_lower_vals = Vec::with_capacity(nnz_lower);

    for r in 0..n {
        let start = row_ptr[r];
        let d_pos = diag_pos[r];

        l_col_idx.extend_from_slice(&col_idx[start..=d_pos]);
        a_lower_vals.extend_from_slice(&values[start..=d_pos]);
    }

    let mut l_values = vec![0.0_f64; nnz_lower];
    let mut inv_l_diag = vec![0.0_f64; n];
    let mut col_in_row = vec![usize::MAX; n];
    let mut shift = 0.0_f64;

    for _attempt in 0..MAX_IC0_SHIFT_ATTEMPTS {
        l_values.copy_from_slice(&a_lower_vals);

        if shift > 0.0 {
            for i in 0..n {
                let diag_idx = l_row_ptr[i + 1] - 1;
                l_values[diag_idx] += shift * diag[i];
            }
        }

        let mut ok = true;

        for i in 0..n {
            let start = l_row_ptr[i];
            let diag_idx = l_row_ptr[i + 1] - 1;

            for q in start..diag_idx {
                col_in_row[l_col_idx[q]] = q;
            }

            let mut diag_acc = l_values[diag_idx];

            for p in start..diag_idx {
                let j = l_col_idx[p];
                let mut sum = l_values[p];
                let j_start = l_row_ptr[j];
                let j_diag = l_row_ptr[j + 1] - 1;

                for q in j_start..j_diag {
                    let k = l_col_idx[q];
                    let ik_pos = col_in_row[k];

                    if ik_pos != usize::MAX {
                        sum -= l_values[ik_pos] * l_values[q];
                    }
                }

                let l_ij = sum * inv_l_diag[j];
                l_values[p] = l_ij;
                diag_acc -= l_ij * l_ij;
            }

            for q in start..diag_idx {
                col_in_row[l_col_idx[q]] = usize::MAX;
            }

            let pivot_tol = 1e-14 * diag[i] * (1.0 + shift);

            if !diag_acc.is_finite() || diag_acc <= pivot_tol {
                ok = false;
                break;
            }

            let l_ii = Elementary::sqrt(diag_acc);

            if !l_ii.is_finite() || l_ii <= 0.0 {
                ok = false;
                break;
            }

            l_values[diag_idx] = l_ii;
            inv_l_diag[i] = 1.0 / l_ii;
        }

        if ok {
            return PreparedPreconditioner::Ic0 {
                l_row_ptr,
                l_col_idx,
                l_values,
                inv_l_diag,
            };
        }

        shift = if shift == 0.0 { 1e-4 } else { shift * 2.0 };
    }

    PreparedPreconditioner::Jacobi {
        inv_diag: inv_diag_fallback,
    }
}

/// Solve a symmetric positive-definite sparse linear system `A x = b` using Preconditioned
/// Conjugate Gradient (`PCG`) with the selected [`SpdPreconditioner`] (`Jacobi`, `Ssor`, or
/// `Ic0`).
///
/// Convergence is checked against the scale-invariant relative residual threshold
/// `‖b - A x‖₂ <= tol * ‖b‖₂` and verified against the recomputed true residual to guard against
/// recursive rounding drift. A zero right-hand side returns the zero vector in `0` iterations.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::FieldLengthMismatch`] if `a` is not square or `b.len() != a.nrows()`,
/// - [`MeshError::NonFiniteCoordinate`] if `tol`, `omega` (for `Ssor`), any entry of `b`, or any
///   iterate becomes non-finite,
/// - [`MeshError::NonPositiveSpacing`] if `tol <= 0.0` or `omega` is outside `(0.0, 2.0)`,
/// - [`MeshError::DegenerateCell`] if `a` has a non-positive diagonal entry or encounters a
///   non-positive curvature `pᵀ A p <= 0`, indicating `a` is not symmetric positive definite.
pub fn solve_spd_pcg(
    a: &SparseCsrMatrix,
    b: &[f64],
    preconditioner: SpdPreconditioner,
    tol: f64,
    max_iters: usize,
) -> Result<(Vec<f64>, CgReport), MeshError> {
    if a.nrows() != a.ncols() {
        return Err(MeshError::FieldLengthMismatch {
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }

    let n = a.nrows();

    if b.len() != n {
        return Err(MeshError::FieldLengthMismatch {
            expected: n,
            actual: b.len(),
        });
    }

    if !tol.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if tol <= 0.0 {
        return Err(MeshError::NonPositiveSpacing);
    }

    if let SpdPreconditioner::Ssor { omega } = preconditioner {
        if !omega.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if omega <= 0.0 || omega >= 2.0 {
            return Err(MeshError::NonPositiveSpacing);
        }
    }

    if b.iter().any(|v| !v.is_finite()) {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if n == 0 {
        return Ok((
            Vec::new(),
            CgReport {
                iterations: 0,
                residual_norm: 0.0,
                converged: true,
            },
        ));
    }

    let b_norm = vec_norm2(b);

    if b_norm == 0.0 {
        return Ok((
            vec![0.0; n],
            CgReport {
                iterations: 0,
                residual_norm: 0.0,
                converged: true,
            },
        ));
    }

    let prep = PreparedPreconditioner::build(a, preconditioner)?;

    let mut b_scaled = Vec::with_capacity(n);

    for &bi in b {
        b_scaled.push(bi / b_norm);
    }

    let mut x = vec![0.0_f64; n];
    let mut r = b_scaled.clone();
    let mut z = vec![0.0_f64; n];
    let mut ap = vec![0.0_f64; n];

    let mut rz_old = prep.apply_and_dot(&r, &mut z);

    if !rz_old.is_finite() || rz_old < 0.0 {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    let mut p = z.clone();

    for iter in 1..=max_iters {
        let pap = matvec_and_dot(a, &p, &mut ap);

        if !pap.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if pap <= 0.0 {
            let true_norm_scaled = recompute_residual(a, &x, &b_scaled, &mut ap, &mut r);

            if true_norm_scaled <= tol {
                for xi in &mut x {
                    *xi *= b_norm;
                }

                let true_norm = recompute_residual(a, &x, b, &mut ap, &mut r);

                return Ok((
                    x,
                    CgReport {
                        iterations: iter - 1,
                        residual_norm: true_norm,
                        converged: true,
                    },
                ));
            }

            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        let alpha = rz_old / pap;

        if !alpha.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        // Fuse x/r update, residual norm-squared, and (for Jacobi) preconditioning + rᵀ z.
        let (r_norm, rz_new_opt) = match &prep {
            PreparedPreconditioner::Jacobi { inv_diag } => {
                let mut r_sq = 0.0_f64;
                let mut rz_acc = 0.0_f64;

                for i in 0..n {
                    x[i] += alpha * p[i];
                    let ri = r[i] - alpha * ap[i];
                    r[i] = ri;
                    r_sq += ri * ri;

                    let zi = inv_diag[i] * ri;
                    z[i] = zi;
                    rz_acc += ri * zi;
                }

                let r_norm = norm_from_sq_or_scaled(r_sq, &r);
                (r_norm, Some(rz_acc))
            }
            _ => {
                let mut r_sq = 0.0_f64;

                for i in 0..n {
                    x[i] += alpha * p[i];
                    let ri = r[i] - alpha * ap[i];
                    r[i] = ri;
                    r_sq += ri * ri;
                }

                let r_norm = norm_from_sq_or_scaled(r_sq, &r);
                (r_norm, None)
            }
        };

        if !r_norm.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if r_norm <= tol {
            let true_norm_scaled = recompute_residual(a, &x, &b_scaled, &mut ap, &mut r);

            if !true_norm_scaled.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            if true_norm_scaled <= tol {
                for xi in &mut x {
                    *xi *= b_norm;
                }

                if x.iter().any(|v| !v.is_finite()) {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                let true_norm = recompute_residual(a, &x, b, &mut ap, &mut r);

                if !true_norm.is_finite() {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                return Ok((
                    x,
                    CgReport {
                        iterations: iter,
                        residual_norm: true_norm,
                        converged: true,
                    },
                ));
            }

            rz_old = prep.apply_and_dot(&r, &mut z);

            if !rz_old.is_finite() || rz_old < 0.0 {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            p.copy_from_slice(&z);
            continue;
        }

        let rz_new = match rz_new_opt {
            Some(val) => val,
            None => prep.apply_and_dot(&r, &mut z),
        };

        if !rz_new.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if rz_new <= 0.0 {
            for xi in &mut x {
                *xi *= b_norm;
            }

            let true_norm = recompute_residual(a, &x, b, &mut ap, &mut r);

            return Ok((
                x,
                CgReport {
                    iterations: iter,
                    residual_norm: true_norm,
                    converged: true_norm <= tol * b_norm,
                },
            ));
        }

        let beta = rz_new / rz_old;

        for (pi, &zi) in p.iter_mut().zip(z.iter()) {
            *pi = zi + beta * *pi;
        }

        rz_old = rz_new;
    }

    for xi in &mut x {
        *xi *= b_norm;
    }

    if x.iter().any(|v| !v.is_finite()) {
        return Err(MeshError::NonFiniteCoordinate);
    }

    let final_norm = recompute_residual(a, &x, b, &mut ap, &mut r);

    if !final_norm.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    Ok((
        x,
        CgReport {
            iterations: max_iters,
            residual_norm: final_norm,
            converged: final_norm <= tol * b_norm,
        },
    ))
}

/// Solve a symmetric positive-definite sparse linear system `A x = b` using Jacobi-preconditioned
/// Conjugate Gradient.
///
/// Equivalent to [`solve_spd_pcg`] with [`SpdPreconditioner::Jacobi`].
///
/// # Errors
///
/// Returns the same errors as [`solve_spd_pcg`]:
/// - [`MeshError::FieldLengthMismatch`] if `a` is not square or `b.len() != a.nrows()`,
/// - [`MeshError::NonFiniteCoordinate`] if `tol`, any entry of `b`, or any iterate becomes
///   non-finite,
/// - [`MeshError::NonPositiveSpacing`] if `tol <= 0.0`,
/// - [`MeshError::DegenerateCell`] if `a` has a non-positive diagonal entry or encounters a
///   non-positive curvature `pᵀ A p <= 0`.
pub fn solve_spd_cg(
    a: &SparseCsrMatrix,
    b: &[f64],
    tol: f64,
    max_iters: usize,
) -> Result<(Vec<f64>, CgReport), MeshError> {
    solve_spd_pcg(a, b, SpdPreconditioner::Jacobi, tol, max_iters)
}

/// Compute all eigenvalues and orthonormal eigenvectors of a dense real symmetric matrix using
/// Householder tridiagonalization (`tred2`) followed by implicit QL with Wilkinson shifts (`tql2`).
///
/// Returns `(eigenvalues, eigenvectors)` sorted in ascending eigenvalue order, where
/// `eigenvectors[row][mode]` holds entry `row` of the unit eigenvector for `eigenvalues[mode]`.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::FieldLengthMismatch`] if any row of `a` does not have length `a.len()`,
/// - [`MeshError::NonFiniteCoordinate`] if any entry of `a` or any intermediate factor is
///   non-finite.
pub fn symmetric_tridiag_eigen(a: &[Vec<f64>]) -> Result<(Vec<f64>, Vec<Vec<f64>>), MeshError> {
    let n = a.len();

    for row in a {
        if row.len() != n {
            return Err(MeshError::FieldLengthMismatch {
                expected: n,
                actual: row.len(),
            });
        }

        if row.iter().any(|v| !v.is_finite()) {
            return Err(MeshError::NonFiniteCoordinate);
        }
    }

    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    if n == 1 {
        return Ok((vec![a[0][0]], vec![vec![1.0]]));
    }

    let mut d = vec![0.0_f64; n * n];

    for i in 0..n {
        d[i * n + i] = a[i][i];

        for j in (i + 1)..n {
            let sym = f64::midpoint(a[i][j], a[j][i]);
            d[i * n + j] = sym;
            d[j * n + i] = sym;
        }
    }

    let (evals, vt_sorted) = symmetric_tridiag_eigen_flat(n, d)?;
    let vecs = unpack_mode_columns(n, &vt_sorted);

    Ok((evals, vecs))
}

/// Compute all eigenvalues and orthonormal eigenvectors of a small-to-medium dense real symmetric
/// matrix using threshold cyclic Jacobi rotations.
///
/// Returns `(eigenvalues, eigenvectors)` where `eigenvalues` are sorted in ascending order and
/// `eigenvectors[row][mode]` holds entry `row` of the unit eigenvector corresponding to
/// `eigenvalues[mode]`.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::FieldLengthMismatch`] if any row of `a` does not have length `a.len()`,
/// - [`MeshError::NonFiniteCoordinate`] if `tol`, any entry of `a`, or any rotated entry is
///   non-finite,
/// - [`MeshError::NonPositiveSpacing`] if `tol <= 0.0`.
pub fn jacobi_symmetric_eigen(
    a: &[Vec<f64>],
    max_sweeps: usize,
    tol: f64,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), MeshError> {
    if !tol.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if tol <= 0.0 {
        return Err(MeshError::NonPositiveSpacing);
    }

    let n = a.len();

    for row in a {
        if row.len() != n {
            return Err(MeshError::FieldLengthMismatch {
                expected: n,
                actual: row.len(),
            });
        }

        if row.iter().any(|v| !v.is_finite()) {
            return Err(MeshError::NonFiniteCoordinate);
        }
    }

    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    if n == 1 {
        return Ok((vec![a[0][0]], vec![vec![1.0]]));
    }

    let mut d = vec![0.0_f64; n * n];

    for i in 0..n {
        d[i * n + i] = a[i][i];

        for j in (i + 1)..n {
            let sym = f64::midpoint(a[i][j], a[j][i]);
            d[i * n + j] = sym;
            d[j * n + i] = sym;
        }
    }

    let (evals, vt_sorted) = jacobi_symmetric_eigen_flat(n, d, max_sweeps, tol)?;
    let vecs = unpack_mode_columns(n, &vt_sorted);

    Ok((evals, vecs))
}

/// Solve the symmetric-definite generalized eigenvalue problem `A x = λ B x` for small-to-medium
/// sparse matrices where `A` is symmetric (possibly positive semi-definite or indefinite) and `B`
/// is symmetric positive definite.
///
/// Factors `B = L Lᵀ` via dense Cholesky decomposition, reduces the problem symmetrically to the
/// standard eigenproblem `(L⁻¹ A L⁻ᵀ) y = λ y` using contiguous row-major triangular solves,
/// computes the full spectrum via Householder tridiagonalization and implicit QL with Wilkinson
/// shifts, and back-transforms `x = L⁻ᵀ y`. Returns `(eigenvalues, eigenvectors)` sorted in
/// ascending eigenvalue order, with `B`-orthonormal generalized eigenvector columns
/// `eigenvectors[row][mode]` satisfying `xᵢᵀ B xⱼ = δᵢⱼ`.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::FieldLengthMismatch`] if `a` or `b` is not square or their dimensions differ,
/// - [`MeshError::NonFiniteCoordinate`] if `tol` or any intermediate factor or eigenvector becomes
///   non-finite,
/// - [`MeshError::NonPositiveSpacing`] if `tol <= 0.0`,
/// - [`MeshError::DegenerateCell`] if `b` is not symmetric positive definite (non-positive
///   Cholesky pivot at the reported row index).
pub fn solve_generalized_spd_eigen(
    a: &SparseCsrMatrix,
    b: &SparseCsrMatrix,
    tol: f64,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), MeshError> {
    if a.nrows() != a.ncols() {
        return Err(MeshError::FieldLengthMismatch {
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }

    if b.nrows() != b.ncols() {
        return Err(MeshError::FieldLengthMismatch {
            expected: b.nrows(),
            actual: b.ncols(),
        });
    }

    let n = a.nrows();

    if b.nrows() != n {
        return Err(MeshError::FieldLengthMismatch {
            expected: n,
            actual: b.nrows(),
        });
    }

    if !tol.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if tol <= 0.0 {
        return Err(MeshError::NonPositiveSpacing);
    }

    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let a_sym = to_symmetrized_flat(a);
    let b_sym = to_symmetrized_flat(b);

    let l = cholesky_lower_flat(n, &b_sym)?;

    // Step 1: Solve L W = A in-place in row-major order (i -> k -> j) so every inner loop streams
    // contiguous rows of W.
    let mut w = a_sym;

    for i in 0..n {
        let l_row = i * n;
        let (w_prev, w_rest) = w.split_at_mut(l_row);
        let w_i = &mut w_rest[..n];

        for k in 0..i {
            let lik = l[l_row + k];

            if lik != 0.0 {
                let w_k = &w_prev[k * n..(k + 1) * n];

                for (wij, &wkj) in w_i.iter_mut().zip(w_k.iter()) {
                    *wij -= lik * wkj;
                }
            }
        }

        let inv_lii = 1.0 / l[l_row + i];

        if !inv_lii.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        for wij in w_i.iter_mut() {
            *wij *= inv_lii;

            if !wij.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }
        }
    }

    // Step 2: Solve C Lᵀ = W on the lower triangle (j <= i) and mirror to form symmetric
    // C = L⁻¹ A L⁻ᵀ.
    let mut c = vec![0.0_f64; n * n];

    for i in 0..n {
        let c_row = i * n;
        let w_row = i * n;

        for j in 0..=i {
            let l_row = j * n;
            let mut sum = w[w_row + j];

            for k in 0..j {
                sum -= l[l_row + k] * c[c_row + k];
            }

            let val = sum / l[l_row + j];

            if !val.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            c[c_row + j] = val;
            c[j * n + i] = val;
        }
    }

    let (evals, y_modes) = symmetric_tridiag_eigen_flat(n, c)?;

    // Step 3: Back-transform generalized eigenvectors x_m = L⁻ᵀ y_m via contiguous row-major SAXPY.
    let mut x_vecs = vec![vec![0.0_f64; n]; n];
    let mut x_col = vec![0.0_f64; n];

    for mode in 0..n {
        let y_col = &y_modes[mode * n..(mode + 1) * n];
        x_col.copy_from_slice(y_col);

        for i in (0..n).rev() {
            let l_row = i * n;
            let xi = x_col[i] / l[l_row + i];

            if !xi.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            x_col[i] = xi;

            for (xk, &lik) in x_col[..i].iter_mut().zip(l[l_row..l_row + i].iter()) {
                *xk -= lik * xi;
            }
        }

        for (row, &val) in x_col.iter().enumerate() {
            x_vecs[row][mode] = val;
        }
    }

    Ok((evals, x_vecs))
}

/// Compute the lowest `options.num_eigenpairs` generalized eigenpairs `(λ, x)` of `A x = λ B x`
/// directly on sparse matrices using preconditioned LOBPCG (Locally Optimal Block Preconditioned
/// Conjugate Gradient) with `B`-orthonormal SVQB stabilization.
///
/// Never forms dense `n × n` matrices: all large operations are sparse matrix-vector products and
/// `O(n)` vector updates, while dense Rayleigh–Ritz projections operate only on tiny `q × q`
/// subspaces (`q <= 3 * (num_eigenpairs + extra_block_size)`).
///
/// Returns `(eigenvalues, eigenvectors, report)` sorted in ascending eigenvalue order, with
/// `B`-orthonormal columns `eigenvectors[row][mode]` (`0 <= row < n`, `0 <= mode < k`) satisfying
/// `xᵢᵀ B xⱼ = δᵢⱼ`.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::FieldLengthMismatch`] if `a` or `b` is not square, their dimensions differ, or
///   `options.num_eigenpairs > a.nrows()`,
/// - [`MeshError::NonFiniteCoordinate`] if `options.tol`, SSOR `omega`, or any intermediate value
///   is non-finite,
/// - [`MeshError::NonPositiveSpacing`] if `options.tol <= 0.0` or SSOR `omega` is outside
///   `(0.0, 2.0)`,
/// - [`MeshError::DegenerateCell`] if `b` is not symmetric positive definite.
#[allow(clippy::type_complexity)]
pub fn solve_generalized_spd_lobpcg(
    a: &SparseCsrMatrix,
    b: &SparseCsrMatrix,
    options: &LobpcgOptions,
) -> Result<(Vec<f64>, Vec<Vec<f64>>, LobpcgReport), MeshError> {
    if a.nrows() != a.ncols() {
        return Err(MeshError::FieldLengthMismatch {
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }

    if b.nrows() != b.ncols() {
        return Err(MeshError::FieldLengthMismatch {
            expected: b.nrows(),
            actual: b.ncols(),
        });
    }

    let n = a.nrows();

    if b.nrows() != n {
        return Err(MeshError::FieldLengthMismatch {
            expected: n,
            actual: b.nrows(),
        });
    }

    if !options.tol.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if options.tol <= 0.0 {
        return Err(MeshError::NonPositiveSpacing);
    }

    if let Some(SpdPreconditioner::Ssor { omega }) = options.preconditioner {
        if !omega.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if omega <= 0.0 || omega >= 2.0 {
            return Err(MeshError::NonPositiveSpacing);
        }
    }

    let k = options.num_eigenpairs;

    if k > n {
        return Err(MeshError::FieldLengthMismatch {
            expected: n,
            actual: k,
        });
    }

    if n == 0 || k == 0 {
        return Ok((
            Vec::new(),
            Vec::new(),
            LobpcgReport {
                iterations: 0,
                residual_norms: Vec::new(),
                max_relative_residual: 0.0,
                converged: true,
            },
        ));
    }

    // Validate positive B diagonal upfront.
    let (_, diag_b) = extract_positive_diagonal_positions(b)?;

    // Build optional preconditioner on A, shifting to A + sigma * B if A has non-positive diagonals.
    let mut shifted_a: Option<SparseCsrMatrix> = None;

    if options.preconditioner.is_some() {
        let diag_a = a.diagonal();
        let needs_shift = diag_a.iter().any(|&d| !d.is_finite() || d <= 0.0);

        if needs_shift {
            let mut min_shift = 0.0_f64;

            for (&da, &db) in diag_a.iter().zip(diag_b.iter()) {
                if da <= 0.0 {
                    min_shift = Float::max(min_shift, (-da) / db);
                }
            }

            let a_max = a.max_abs_entry();
            let b_max = b.max_abs_entry();
            let margin = if a_max > 0.0 && b_max > 0.0 {
                Float::max(1e-2 * (a_max / b_max), 1e-6)
            } else {
                1.0
            };
            let sigma = min_shift + margin;
            shifted_a = Some(a.add_scaled(1.0, b, sigma)?);
        }
    }

    let prec: Option<PreparedPreconditioner<'_>> = match options.preconditioner {
        Some(kind) => {
            let target = shifted_a.as_ref().unwrap_or(a);
            Some(PreparedPreconditioner::build(target, kind)?)
        }
        None => None,
    };

    let m = k.saturating_add(options.extra_block_size).min(n);
    let a_scale = a.max_abs_entry();

    // Deterministic reproducible initial block X (n x m) via SplitMix64.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64
        ^ ((n as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        ^ ((m as u64).wrapping_mul(0x94d0_49bb_1331_11eb));
    let mut x = Vec::with_capacity(m);

    for _ in 0..m {
        let mut col = Vec::with_capacity(n);

        for _ in 0..n {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;

            // Map upper 53 bits uniformly into [-1.0, 1.0].
            let unit = ((z >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
            col.push(2.0 * unit - 1.0);
        }

        x.push(col);
    }

    let mut bx = block_matvec(b, &x);
    let kept_x = svqb_b_orthonormalize(&mut x, &mut bx, None, 1e-12, true)?;

    if kept_x < m {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    let mut ax = block_matvec(a, &x);
    let mut evals = rayleigh_ritz_rotate(&mut x, &mut ax, &mut bx)?;

    let mut p: Vec<Vec<f64>> = Vec::new();

    let mut residuals: Vec<Vec<f64>> = vec![vec![0.0_f64; n]; m];
    let mut rel_res = vec![0.0_f64; m];
    let mut prec_tmp = vec![0.0_f64; n];

    for iter in 0..=options.max_iters {
        let mut max_rel_k = 0.0_f64;

        for j in 0..m {
            let lam = evals[j];
            let r_j = &mut residuals[j];
            let ax_j = &ax[j];
            let bx_j = &bx[j];
            let mut r_sq = 0.0_f64;

            for i in 0..n {
                let ri = ax_j[i] - lam * bx_j[i];
                r_j[i] = ri;
                r_sq += ri * ri;
            }

            let r_norm = norm_from_sq_or_scaled(r_sq, r_j);
            let rel = lobpcg_relative_residual(r_norm, lam, &x[j], ax_j, bx_j, a_scale);
            rel_res[j] = rel;

            if j < k {
                max_rel_k = Float::max(max_rel_k, rel);
            }
        }

        if max_rel_k <= options.tol || iter == options.max_iters {
            // Recompute exact A*X and B*X, re-orthonormalize, and verify true residuals.
            bx = block_matvec(b, &x);
            let kept = svqb_b_orthonormalize(&mut x, &mut bx, None, 1e-12, true)?;

            if kept < k {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            ax = block_matvec(a, &x);
            evals = rayleigh_ritz_rotate(&mut x, &mut ax, &mut bx)?;

            let mut true_res_norms = Vec::with_capacity(k);
            let mut true_max_rel = 0.0_f64;

            for j in 0..k {
                let lam = evals[j];
                let r_j = &mut residuals[j];
                let mut r_sq = 0.0_f64;

                for i in 0..n {
                    let ri = ax[j][i] - lam * bx[j][i];
                    r_j[i] = ri;
                    r_sq += ri * ri;
                }

                let r_norm = norm_from_sq_or_scaled(r_sq, r_j);
                let rel = lobpcg_relative_residual(r_norm, lam, &x[j], &ax[j], &bx[j], a_scale);

                true_res_norms.push(r_norm);
                true_max_rel = Float::max(true_max_rel, rel);
            }

            if true_max_rel <= options.tol || iter == options.max_iters {
                let evecs = pack_column_vectors(n, &x[..k]);

                return Ok((
                    evals[..k].to_vec(),
                    evecs,
                    LobpcgReport {
                        iterations: iter,
                        residual_norms: true_res_norms,
                        max_relative_residual: true_max_rel,
                        converged: true_max_rel <= options.tol,
                    },
                ));
            }

            // Drift detected: drop P and continue from refreshed X, AX, BX.
            p.clear();
            continue;
        }

        // Collect active (unconverged) preconditioned residuals W.
        let mut w: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut active_indices: Vec<usize> = Vec::with_capacity(m);

        for j in 0..m {
            let lock_thresh = if j < k {
                0.25 * options.tol
            } else {
                options.tol
            };

            if rel_res[j] <= lock_thresh {
                continue;
            }

            active_indices.push(j);

            if let Some(ref precond) = prec {
                let _ = precond.apply_and_dot(&residuals[j], &mut prec_tmp);
                w.push(prec_tmp.clone());
            } else {
                w.push(residuals[j].clone());
            }
        }

        // Project W B-orthogonal to X once before B*W, then refine once after B*W.
        project_b_orthogonal_values_only(&mut w, &x, &bx);
        let mut bw = block_matvec(b, &w);
        project_b_orthogonal_once(&mut w, &mut bw, None, &x, &bx, None);

        let _w_kept = svqb_b_orthonormalize(&mut w, &mut bw, None, 1e-10, false)?;

        // If preconditioning mapped every active residual into span(X), fall back to
        // unpreconditioned residuals for this step so search progress never stalls.
        if w.is_empty() && prec.is_some() && !active_indices.is_empty() {
            for &j in &active_indices {
                w.push(residuals[j].clone());
            }

            project_b_orthogonal_values_only(&mut w, &x, &bx);
            bw = block_matvec(b, &w);
            project_b_orthogonal_once(&mut w, &mut bw, None, &x, &bx, None);
            let _ = svqb_b_orthonormalize(&mut w, &mut bw, None, 1e-10, false)?;
        }

        let aw = block_matvec(a, &w);

        // Project previous search directions P B-orthogonal to [X, W], then compute exact B*P
        // and A*P after SVQB orthonormalization so H = Sᵀ A S never suffers AP cancellation drift.
        let mut bp: Vec<Vec<f64>> = Vec::new();
        let mut ap: Vec<Vec<f64>> = Vec::new();

        if !p.is_empty() {
            let p_orig_norms: Vec<f64> = p.iter().map(|v| vec_norm2(v)).collect();

            project_b_orthogonal_values_only(&mut p, &x, &bx);
            project_b_orthogonal_values_only(&mut p, &w, &bw);

            let mut keep_idx = 0_usize;

            for i in 0..p.len() {
                let new_norm = vec_norm2(&p[i]);

                if p_orig_norms[i] > 0.0 && new_norm > 1e-6 * p_orig_norms[i] {
                    if keep_idx != i {
                        p.swap(keep_idx, i);
                    }

                    keep_idx += 1;
                }
            }

            p.truncate(keep_idx);

            if !p.is_empty() {
                bp = block_matvec(b, &p);
                project_b_orthogonal_once(&mut p, &mut bp, None, &x, &bx, None);
                project_b_orthogonal_once(&mut p, &mut bp, None, &w, &bw, None);

                let _p_kept = svqb_b_orthonormalize(&mut p, &mut bp, None, 1e-8, false)?;
                ap = block_matvec(a, &p);
            }
        }

        let w_len = w.len();
        let p_len = p.len();

        if w_len == 0 && p_len == 0 {
            bx = block_matvec(b, &x);
            ax = block_matvec(a, &x);
            evals = rayleigh_ritz_rotate(&mut x, &mut ax, &mut bx)?;

            let mut true_res_norms = Vec::with_capacity(k);
            let mut true_max_rel = 0.0_f64;

            for j in 0..k {
                let lam = evals[j];
                let mut r_sq = 0.0_f64;

                for i in 0..n {
                    let ri = ax[j][i] - lam * bx[j][i];
                    residuals[j][i] = ri;
                    r_sq += ri * ri;
                }

                let r_norm = norm_from_sq_or_scaled(r_sq, &residuals[j]);
                let rel = lobpcg_relative_residual(r_norm, lam, &x[j], &ax[j], &bx[j], a_scale);
                true_res_norms.push(r_norm);
                true_max_rel = Float::max(true_max_rel, rel);
            }

            let evecs = pack_column_vectors(n, &x[..k]);

            return Ok((
                evals[..k].to_vec(),
                evecs,
                LobpcgReport {
                    iterations: iter,
                    residual_norms: true_res_norms,
                    max_relative_residual: true_max_rel,
                    converged: true_max_rel <= options.tol,
                },
            ));
        }

        // Form symmetric projected stiffness H = Sᵀ (A S) on the B-orthonormal basis S = [X, W, P].
        let q = m + w_len + p_len;
        let mut h = vec![0.0_f64; q * q];

        for row_idx in 0..q {
            let s_row: &[f64] = if row_idx < m {
                &x[row_idx]
            } else if row_idx < m + w_len {
                &w[row_idx - m]
            } else {
                &p[row_idx - m - w_len]
            };

            for col_idx in row_idx..q {
                let as_col: &[f64] = if col_idx < m {
                    &ax[col_idx]
                } else if col_idx < m + w_len {
                    &aw[col_idx - m]
                } else {
                    &ap[col_idx - m - w_len]
                };

                let val = dot(s_row, as_col);
                h[row_idx * q + col_idx] = val;
                h[col_idx * q + row_idx] = val;
            }
        }

        let (theta, modes) = symmetric_tridiag_eigen_flat(q, h)?;
        evals.clear();
        evals.extend_from_slice(&theta[..m]);

        // Update search directions P_new = W C_W + P C_P and iterates X_new = X C_X + P_new.
        let mut p_new: Vec<Vec<f64>> = Vec::with_capacity(m);

        let mut x_new: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut ax_new: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut bx_new: Vec<Vec<f64>> = Vec::with_capacity(m);

        for mode in 0..m {
            let c_mode = &modes[mode * q..(mode + 1) * q];

            let mut p_col = vec![0.0_f64; n];
            let mut ap_col = vec![0.0_f64; n];
            let mut bp_col = vec![0.0_f64; n];
            let mut p_coeff_sq = 0.0_f64;

            for wi in 0..w_len {
                let coeff = c_mode[m + wi];

                if coeff != 0.0 {
                    p_coeff_sq += coeff * coeff;
                    axpy(coeff, &w[wi], &mut p_col);
                    axpy(coeff, &aw[wi], &mut ap_col);
                    axpy(coeff, &bw[wi], &mut bp_col);
                }
            }

            for pi in 0..p_len {
                let coeff = c_mode[m + w_len + pi];

                if coeff != 0.0 {
                    p_coeff_sq += coeff * coeff;
                    axpy(coeff, &p[pi], &mut p_col);
                    axpy(coeff, &ap[pi], &mut ap_col);
                    axpy(coeff, &bp[pi], &mut bp_col);
                }
            }

            let mut x_col = p_col.clone();
            let mut ax_col = ap_col;
            let mut bx_col = bp_col;

            for xi in 0..m {
                let coeff = c_mode[xi];

                if coeff != 0.0 {
                    axpy(coeff, &x[xi], &mut x_col);
                    axpy(coeff, &ax[xi], &mut ax_col);
                    axpy(coeff, &bx[xi], &mut bx_col);
                }
            }

            x_new.push(x_col);
            ax_new.push(ax_col);
            bx_new.push(bx_col);

            if p_coeff_sq > 1e-24 {
                p_new.push(p_col);
            }
        }

        x = x_new;
        ax = ax_new;
        bx = bx_new;
        p = p_new;

        // Periodic refresh of recurred A*X, B*X and B-orthogonality to prevent drift.
        if (iter + 1) % 25 == 0 {
            bx = block_matvec(b, &x);
            let _ = svqb_b_orthonormalize(&mut x, &mut bx, None, 1e-12, true)?;
            ax = block_matvec(a, &x);
            evals = rayleigh_ritz_rotate(&mut x, &mut ax, &mut bx)?;
        }
    }

    unreachable!("LOBPCG loop always exits at iter == options.max_iters")
}

// ---------------------------------------------------------------------------
// Internal linear algebra helpers
// ---------------------------------------------------------------------------

#[inline]
fn matvec_into(a: &SparseCsrMatrix, x: &[f64], out: &mut [f64]) {
    let row_ptr = a.row_ptr();
    let col_idx = a.col_idx();
    let values = a.values();

    for (row, out_val) in out.iter_mut().enumerate() {
        let start = row_ptr[row];
        let end = row_ptr[row + 1];
        let mut sum = 0.0_f64;

        for p in start..end {
            sum += values[p] * x[col_idx[p]];
        }

        *out_val = sum;
    }
}

/// Fused sparse matrix-vector product `out = A x` and inner product `xᵀ (A x)`.
#[inline]
fn matvec_and_dot(a: &SparseCsrMatrix, x: &[f64], out: &mut [f64]) -> f64 {
    let row_ptr = a.row_ptr();
    let col_idx = a.col_idx();
    let values = a.values();
    let mut xax = 0.0_f64;

    for (row, out_val) in out.iter_mut().enumerate() {
        let start = row_ptr[row];
        let end = row_ptr[row + 1];
        let mut sum = 0.0_f64;

        for p in start..end {
            sum += values[p] * x[col_idx[p]];
        }

        *out_val = sum;
        xax += x[row] * sum;
    }

    xax
}

#[inline]
fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi += alpha * xi;
    }
}

#[inline]
fn norm_from_sq_or_scaled(norm_sq: f64, v: &[f64]) -> f64 {
    if norm_sq == 0.0 {
        return 0.0;
    }

    if norm_sq.is_finite() && norm_sq > NORM_SQ_SAFE_MIN && norm_sq < NORM_SQ_SAFE_MAX {
        Elementary::sqrt(norm_sq)
    } else {
        vec_norm2(v)
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (&x, &y)| acc + x * y)
}

fn block_matvec(a: &SparseCsrMatrix, vecs: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.nrows();
    let mut out = Vec::with_capacity(vecs.len());

    for v in vecs {
        let mut y = vec![0.0_f64; n];
        matvec_into(a, v, &mut y);
        out.push(y);
    }

    out
}

#[inline]
fn lobpcg_relative_residual(
    res_norm: f64,
    lambda: f64,
    x: &[f64],
    ax: &[f64],
    bx: &[f64],
    a_scale: f64,
) -> f64 {
    let ax_norm = vec_norm2(ax);
    let bx_norm = vec_norm2(bx);
    let x_norm = vec_norm2(x);
    let denom = Float::max(
        Float::max(ax_norm, Magnitude::abs(lambda) * bx_norm),
        Float::max(a_scale * x_norm * 1e-2, 1e-30),
    );

    res_norm / denom
}

fn project_b_orthogonal_values_only(
    target: &mut [Vec<f64>],
    basis: &[Vec<f64>],
    basis_b: &[Vec<f64>],
) {
    for t in target.iter_mut() {
        for (bj, bbj) in basis.iter().zip(basis_b.iter()) {
            let c = dot(bbj, t);

            if c != 0.0 {
                axpy(-c, bj, t);
            }
        }
    }
}

fn project_b_orthogonal_once(
    target: &mut [Vec<f64>],
    target_b: &mut [Vec<f64>],
    mut target_a: Option<&mut [Vec<f64>]>,
    basis: &[Vec<f64>],
    basis_b: &[Vec<f64>],
    basis_a: Option<&[Vec<f64>]>,
) {
    for idx in 0..target.len() {
        for j in 0..basis.len() {
            let c = dot(&basis_b[j], &target[idx]);

            if c != 0.0 {
                axpy(-c, &basis[j], &mut target[idx]);
                axpy(-c, &basis_b[j], &mut target_b[idx]);

                if let (Some(ta), Some(ba)) = (target_a.as_deref_mut(), basis_a) {
                    axpy(-c, &ba[j], &mut ta[idx]);
                }
            }
        }
    }
}

/// Rank-revealing SVQB `B`-orthonormalization of a block of column vectors `vecs` (with matching
/// `b_vecs = B * vecs` and optional `a_vecs = A * vecs`), dropping numerically dependent columns.
fn svqb_b_orthonormalize(
    vecs: &mut Vec<Vec<f64>>,
    b_vecs: &mut Vec<Vec<f64>>,
    mut a_vecs: Option<&mut Vec<Vec<f64>>>,
    drop_tol: f64,
    strict_spd_check: bool,
) -> Result<usize, MeshError> {
    for pass in 0..2 {
        let count = vecs.len();

        if count == 0 {
            return Ok(0);
        }

        let n = vecs[0].len();
        let mut kept_v = Vec::with_capacity(count);
        let mut kept_bv = Vec::with_capacity(count);
        let mut kept_av = a_vecs.as_ref().map(|_| Vec::with_capacity(count));

        for idx in 0..count {
            let ip = dot(&vecs[idx], &b_vecs[idx]);
            let vn = vec_norm2(&vecs[idx]);
            let bvn = vec_norm2(&b_vecs[idx]);

            if !ip.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            if vn == 0.0 {
                continue;
            }

            if strict_spd_check && ip < -1e-10 * vn * bvn {
                return Err(MeshError::DegenerateCell { cell_index: 0 });
            }

            if ip <= 1e-28 * vn * bvn || ip <= 0.0 {
                if strict_spd_check {
                    return Err(MeshError::DegenerateCell { cell_index: 0 });
                }

                continue;
            }

            let inv_s = 1.0 / Elementary::sqrt(ip);
            let mut v_scaled = vecs[idx].clone();
            let mut bv_scaled = b_vecs[idx].clone();

            for x in &mut v_scaled {
                *x *= inv_s;
            }

            for x in &mut bv_scaled {
                *x *= inv_s;
            }

            kept_v.push(v_scaled);
            kept_bv.push(bv_scaled);

            if let (Some(av_src), Some(av_dst)) = (a_vecs.as_deref(), kept_av.as_mut()) {
                let mut av_scaled = av_src[idx].clone();

                for x in &mut av_scaled {
                    *x *= inv_s;
                }

                av_dst.push(av_scaled);
            }
        }

        let s = kept_v.len();

        if s == 0 {
            vecs.clear();
            b_vecs.clear();

            if let Some(av) = a_vecs.as_deref_mut() {
                av.clear();
            }

            return Ok(0);
        }

        if s == 1 {
            *vecs = kept_v;
            *b_vecs = kept_bv;

            if let (Some(av_dst), Some(av_src)) = (a_vecs.as_deref_mut(), kept_av) {
                *av_dst = av_src;
            }

            return Ok(1);
        }

        // Form symmetric Gram matrix G = Vᵀ B V (unit diagonal).
        let mut gram = vec![0.0_f64; s * s];

        for i in 0..s {
            gram[i * s + i] = 1.0;

            for j in (i + 1)..s {
                let val = f64::midpoint(dot(&kept_v[i], &kept_bv[j]), dot(&kept_v[j], &kept_bv[i]));
                gram[i * s + j] = val;
                gram[j * s + i] = val;
            }
        }

        let (g_evals, g_modes) = symmetric_tridiag_eigen_flat(s, gram)?;
        let g_max = g_evals[s - 1];

        if !g_max.is_finite() || g_max <= 0.0 {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        if strict_spd_check && g_evals[0] <= CHOLESKY_PIVOT_REL_TOL * g_max {
            return Err(MeshError::DegenerateCell { cell_index: 0 });
        }

        let thresh = drop_tol * g_max;
        let mut first_kept = s;

        for (r, &ev) in g_evals.iter().enumerate() {
            if ev > thresh {
                first_kept = r;
                break;
            }
        }

        let out_count = s - first_kept;
        let mut new_v = Vec::with_capacity(out_count);
        let mut new_bv = Vec::with_capacity(out_count);
        let mut new_av = a_vecs.as_ref().map(|_| Vec::with_capacity(out_count));

        for r in first_kept..s {
            let inv_sqrt = 1.0 / Elementary::sqrt(g_evals[r]);
            let u = &g_modes[r * s..(r + 1) * s];

            let mut v_col = vec![0.0_f64; n];
            let mut bv_col = vec![0.0_f64; n];
            let mut av_col = a_vecs.as_ref().map(|_| vec![0.0_f64; n]);

            for i in 0..s {
                let coeff = u[i] * inv_sqrt;

                if coeff != 0.0 {
                    axpy(coeff, &kept_v[i], &mut v_col);
                    axpy(coeff, &kept_bv[i], &mut bv_col);

                    if let (Some(av_src), Some(av_dst)) = (kept_av.as_deref(), av_col.as_mut()) {
                        axpy(coeff, &av_src[i], av_dst);
                    }
                }
            }

            new_v.push(v_col);
            new_bv.push(bv_col);

            if let (Some(av_vec), Some(col)) = (new_av.as_mut(), av_col) {
                av_vec.push(col);
            }
        }

        *vecs = new_v;
        *b_vecs = new_bv;

        if let (Some(av_dst), Some(av_src)) = (a_vecs.as_deref_mut(), new_av) {
            *av_dst = av_src;
        }

        // One pass suffices when well-conditioned; run a second pass only if near-collinear.
        if pass == 1 || first_kept == s || g_evals[first_kept] >= 1e-4 * g_max {
            return Ok(vecs.len());
        }
    }

    Ok(vecs.len())
}

/// Perform exact Rayleigh–Ritz diagonalization on a `B`-orthonormal block `(x, ax, bx)` and
/// rotate all three blocks in-place into ascending Ritz order.
fn rayleigh_ritz_rotate(
    x: &mut Vec<Vec<f64>>,
    ax: &mut Vec<Vec<f64>>,
    bx: &mut Vec<Vec<f64>>,
) -> Result<Vec<f64>, MeshError> {
    let m = x.len();

    if m == 0 {
        return Ok(Vec::new());
    }

    let n = x[0].len();
    let mut h = vec![0.0_f64; m * m];

    for i in 0..m {
        h[i * m + i] = dot(&x[i], &ax[i]);

        for j in (i + 1)..m {
            let val = f64::midpoint(dot(&x[i], &ax[j]), dot(&x[j], &ax[i]));
            h[i * m + j] = val;
            h[j * m + i] = val;
        }
    }

    let (evals, modes) = symmetric_tridiag_eigen_flat(m, h)?;

    let mut x_new = Vec::with_capacity(m);
    let mut ax_new = Vec::with_capacity(m);
    let mut bx_new = Vec::with_capacity(m);

    for mode in 0..m {
        let u = &modes[mode * m..(mode + 1) * m];
        let mut x_col = vec![0.0_f64; n];
        let mut ax_col = vec![0.0_f64; n];
        let mut bx_col = vec![0.0_f64; n];

        for i in 0..m {
            let coeff = u[i];

            if coeff != 0.0 {
                axpy(coeff, &x[i], &mut x_col);
                axpy(coeff, &ax[i], &mut ax_col);
                axpy(coeff, &bx[i], &mut bx_col);
            }
        }

        x_new.push(x_col);
        ax_new.push(ax_col);
        bx_new.push(bx_col);
    }

    *x = x_new;
    *ax = ax_new;
    *bx = bx_new;

    Ok(evals)
}

fn pack_column_vectors(n: usize, cols: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let k = cols.len();
    let mut out = vec![vec![0.0_f64; k]; n];

    for (mode, col) in cols.iter().enumerate() {
        for (row, &val) in col.iter().enumerate() {
            out[row][mode] = val;
        }
    }

    out
}

/// Householder tridiagonalization (`tred2`) followed by implicit QL with Wilkinson shifts (`tql2`)
/// operating on a flat row-major symmetric `n × n` matrix.
///
/// Returns `(sorted_eigenvalues, sorted_mode_major_eigenvectors)` where mode `m` occupies
/// `sorted_mode_major_eigenvectors[m * n .. (m + 1) * n]`.
fn symmetric_tridiag_eigen_flat(
    n: usize,
    mut z: Vec<f64>,
) -> Result<(Vec<f64>, Vec<f64>), MeshError> {
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    if n == 1 {
        if !z[0].is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        return Ok((vec![z[0]], vec![1.0]));
    }

    let max_abs = z
        .iter()
        .fold(0.0_f64, |acc, &v| Float::max(acc, Magnitude::abs(v)));

    if !max_abs.is_finite() {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if max_abs == 0.0 {
        let mut eye = vec![0.0_f64; n * n];

        for i in 0..n {
            eye[i * n + i] = 1.0;
        }

        return Ok((vec![0.0; n], eye));
    }

    // Scale extreme matrices into unit range to eliminate intermediate underflow/overflow.
    let rescale = if max_abs > 1e100 || max_abs < 1e-100 {
        let inv = 1.0 / max_abs;

        for v in &mut z {
            *v *= inv;
        }

        max_abs
    } else {
        1.0
    };

    let mut d = vec![0.0_f64; n];
    let mut e = vec![0.0_f64; n];

    // Phase 1: Contiguous row-major Householder tridiagonalization (EISPACK tred2).
    for i in (1..n).rev() {
        let l = i - 1;
        let i_row = i * n;
        let mut h = 0.0_f64;
        let mut scale = 0.0_f64;

        if l > 0 {
            for k in 0..=l {
                scale += Magnitude::abs(z[i_row + k]);
            }

            if scale == 0.0 {
                e[i] = z[i_row + l];
            } else {
                for k in 0..=l {
                    let v = z[i_row + k] / scale;
                    z[i_row + k] = v;
                    h += v * v;
                }

                let f0 = z[i_row + l];
                let g = if f0 >= 0.0 {
                    -Elementary::sqrt(h)
                } else {
                    Elementary::sqrt(h)
                };

                e[i] = scale * g;
                h -= f0 * g;
                z[i_row + l] = f0 - g;

                // Form e[0..=l] = A_sub * u using only contiguous lower-triangle row reads.
                for slot in &mut e[..=l] {
                    *slot = 0.0;
                }

                for j in 0..=l {
                    let uj = z[i_row + j];
                    let j_row = j * n;
                    let mut g_acc = z[j_row + j] * uj;

                    for k in 0..j {
                        let zjk = z[j_row + k];
                        g_acc += zjk * z[i_row + k];
                        e[k] += zjk * uj;
                    }

                    e[j] += g_acc;
                }

                let mut f = 0.0_f64;

                for j in 0..=l {
                    let uj = z[i_row + j];
                    let pj = e[j] / h;
                    e[j] = pj;
                    f += pj * uj;
                    z[j * n + i] = uj / h;
                }

                let hh = f / (h + h);

                for j in 0..=l {
                    e[j] -= hh * z[i_row + j];
                }

                // Rank-2 symmetric update of the lower triangle: A_sub -= u qᵀ + q uᵀ.
                for j in 0..=l {
                    let uj = z[i_row + j];
                    let qj = e[j];
                    let j_row = j * n;

                    for k in 0..=j {
                        z[j_row + k] -= uj * e[k] + qj * z[i_row + k];
                    }
                }
            }
        } else {
            e[i] = z[i_row + l];
        }

        d[i] = h;
    }

    // Phase 2: Accumulate orthogonal transformation Q in contiguous row-major order.
    d[0] = 0.0;
    e[0] = 0.0;
    let mut work = vec![0.0_f64; n];

    for i in 0..n {
        let i_row = i * n;

        if d[i] != 0.0 {
            for slot in &mut work[..i] {
                *slot = 0.0;
            }

            for m in 0..i {
                let um = z[i_row + m];
                let q_row = &z[m * n..m * n + i];

                for (wj, &qmj) in work[..i].iter_mut().zip(q_row.iter()) {
                    *wj += um * qmj;
                }
            }

            for k in 0..i {
                let uk_div_h = z[k * n + i];
                let q_row = &mut z[k * n..k * n + i];

                for (qkj, &wj) in q_row.iter_mut().zip(work[..i].iter()) {
                    *qkj -= uk_div_h * wj;
                }
            }
        }

        d[i] = z[i_row + i];
        z[i_row + i] = 1.0;

        for j in 0..i {
            z[i_row + j] = 0.0;
            z[j * n + i] = 0.0;
        }
    }

    // Transpose Q into mode-major Qᵀ so every Givens rotation in tql2 streams two contiguous rows.
    let mut qt = vec![0.0_f64; n * n];

    for row in 0..n {
        let r_off = row * n;

        for col in 0..n {
            qt[col * n + row] = z[r_off + col];
        }
    }

    drop(z);

    // Phase 3: Implicit QL with Wilkinson shifts (EISPACK tql2) on tridiagonal (d, e).
    for i in 1..n {
        e[i - 1] = e[i];
    }

    e[n - 1] = 0.0;

    let mut f = 0.0_f64;
    let mut tst1 = 0.0_f64;
    let mut stalled_at: Option<usize> = None;

    for l in 0..n {
        tst1 = Float::max(tst1, Magnitude::abs(d[l]) + Magnitude::abs(e[l]));

        let mut m = l;

        while m < n - 1 {
            if Magnitude::abs(e[m]) <= f64::EPSILON * tst1 {
                break;
            }

            m += 1;
        }

        if m == l {
            d[l] += f;
            continue;
        }

        let mut iter = 0_usize;

        loop {
            iter += 1;

            if iter > MAX_TQL2_ITERS_PER_EVAL {
                stalled_at = Some(l);
                break;
            }

            let g = d[l];
            let mut p = (d[l + 1] - g) / (2.0 * e[l]);
            let r = Float::hypot(p, 1.0);
            let shift_denom = if p >= 0.0 { p + r } else { p - r };

            d[l] = e[l] / shift_denom;
            d[l + 1] = e[l] * shift_denom;
            let dl1 = d[l + 1];
            let h_shift = g - d[l];

            for dk in &mut d[(l + 2)..n] {
                *dk -= h_shift;
            }

            f += h_shift;

            p = d[m];
            let mut c = 1.0_f64;
            let mut c2 = 1.0_f64;
            let mut c3 = 1.0_f64;
            let el1 = e[l + 1];
            let mut s = 0.0_f64;
            let mut s2 = 0.0_f64;

            for i in (l..m).rev() {
                c3 = c2;
                c2 = c;
                s2 = s;
                let g_rot = c * e[i];
                let h_rot = c * p;
                let r_rot = Float::hypot(p, e[i]);

                e[i + 1] = s * r_rot;
                s = e[i] / r_rot;
                c = p / r_rot;
                p = c * d[i] - s * g_rot;
                d[i + 1] = h_rot + s * (c * g_rot + s * d[i]);

                let (left, right) = qt.split_at_mut((i + 1) * n);
                let row_i = &mut left[i * n..(i + 1) * n];
                let row_ip1 = &mut right[..n];

                for (xi, xip1) in row_i.iter_mut().zip(row_ip1.iter_mut()) {
                    let h_val = *xip1;
                    *xip1 = s * *xi + c * h_val;
                    *xi = c * *xi - s * h_val;
                }
            }

            p = -s * s2 * c3 * el1 * e[l] / dl1;
            e[l] = s * p;
            d[l] = c * p;

            if Magnitude::abs(e[l]) <= f64::EPSILON * tst1 {
                break;
            }
        }

        if stalled_at.is_some() {
            break;
        }

        d[l] += f;
    }

    if let Some(start_l) = stalled_at {
        // Reconstruct remaining tridiagonal matrix and finish cleanly with cyclic Jacobi.
        for dk in &mut d[start_l..n] {
            *dk += f;
        }

        let mut tridiag = vec![0.0_f64; n * n];

        for i in 0..n {
            tridiag[i * n + i] = d[i];

            if i >= start_l && i + 1 < n {
                tridiag[i * n + (i + 1)] = e[i];
                tridiag[(i + 1) * n + i] = e[i];
            }
        }

        let (mut evals, v_sub) =
            jacobi_symmetric_eigen_flat(n, tridiag, DEFAULT_JACOBI_SWEEPS, 1e-14)?;
        let mut combined = vec![0.0_f64; n * n];

        for mode in 0..n {
            let v_mode = &v_sub[mode * n..(mode + 1) * n];
            let out_row = &mut combined[mode * n..(mode + 1) * n];

            for k in 0..n {
                let coeff = v_mode[k];

                if coeff != 0.0 {
                    axpy(coeff, &qt[k * n..(k + 1) * n], out_row);
                }
            }
        }

        if rescale != 1.0 {
            for ev in &mut evals {
                *ev *= rescale;
            }
        }

        return Ok((evals, combined));
    }

    if d.iter().any(|v| !v.is_finite()) || qt.iter().any(|v| !v.is_finite()) {
        return Err(MeshError::NonFiniteCoordinate);
    }

    if rescale != 1.0 {
        for ev in &mut d {
            *ev *= rescale;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[i].total_cmp(&d[j]));

    let evals: Vec<f64> = order.iter().map(|&i| d[i]).collect();
    let mut qt_sorted = Vec::with_capacity(n * n);

    for &orig_mode in &order {
        qt_sorted.extend_from_slice(&qt[orig_mode * n..(orig_mode + 1) * n]);
    }

    Ok((evals, qt_sorted))
}

fn vec_norm2(v: &[f64]) -> f64 {
    let scale = v
        .iter()
        .fold(0.0_f64, |acc, &x| Float::max(acc, Magnitude::abs(x)));

    if scale == 0.0 {
        return 0.0;
    }

    let mut sum_sq = 0.0_f64;

    for &x in v {
        let scaled = x / scale;
        sum_sq += scaled * scaled;
    }

    scale * Elementary::sqrt(sum_sq)
}

fn recompute_residual(
    a: &SparseCsrMatrix,
    x: &[f64],
    b: &[f64],
    ax_buf: &mut [f64],
    r_out: &mut [f64],
) -> f64 {
    matvec_into(a, x, ax_buf);

    for ((ri, &bi), &axi) in r_out.iter_mut().zip(b.iter()).zip(ax_buf.iter()) {
        *ri = bi - axi;
    }

    vec_norm2(r_out)
}

fn to_symmetrized_flat(m: &SparseCsrMatrix) -> Vec<f64> {
    let n = m.nrows();
    let mut flat = vec![0.0_f64; n * n];

    for r in 0..n {
        let row_offset = r * n;

        for (c, val) in m.row_entries(r) {
            flat[row_offset + c] = val;
        }
    }

    for i in 0..n {
        for j in (i + 1)..n {
            let avg = f64::midpoint(flat[i * n + j], flat[j * n + i]);
            flat[i * n + j] = avg;
            flat[j * n + i] = avg;
        }
    }

    flat
}

fn cholesky_lower_flat(n: usize, b_sym: &[f64]) -> Result<Vec<f64>, MeshError> {
    let mut l = vec![0.0_f64; n * n];

    for i in 0..n {
        let i_row = i * n;

        for j in 0..=i {
            let j_row = j * n;
            let mut sum = b_sym[i_row + j];

            for k in 0..j {
                sum -= l[i_row + k] * l[j_row + k];
            }

            if i == j {
                let pivot_tol = CHOLESKY_PIVOT_REL_TOL * Float::max(b_sym[i_row + i], 0.0);

                if !sum.is_finite() || sum <= pivot_tol {
                    return Err(MeshError::DegenerateCell { cell_index: i });
                }

                l[i_row + i] = Elementary::sqrt(sum);
            } else {
                let val = sum / l[j_row + j];

                if !val.is_finite() {
                    return Err(MeshError::NonFiniteCoordinate);
                }

                l[i_row + j] = val;
            }
        }
    }

    Ok(l)
}

/// Core cyclic Jacobi eigensolver operating on a flat row-major symmetric matrix `d` (`n × n`).
///
/// Returns `(sorted_eigenvalues, sorted_mode_major_eigenvectors)` where mode `m` occupies
/// `sorted_mode_major_eigenvectors[m * n .. (m + 1) * n]`.
fn jacobi_symmetric_eigen_flat(
    n: usize,
    mut d: Vec<f64>,
    max_sweeps: usize,
    tol: f64,
) -> Result<(Vec<f64>, Vec<f64>), MeshError> {
    let mut vt = vec![0.0_f64; n * n];

    for i in 0..n {
        vt[i * n + i] = 1.0;
    }

    let scale = d
        .iter()
        .fold(0.0_f64, |acc, &x| Float::max(acc, Magnitude::abs(x)));

    if scale == 0.0 {
        return Ok((vec![0.0; n], vt));
    }

    let threshold = tol * scale;
    let n_sq_f64 = (n * n) as f64;

    for sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        let mut sum_off = 0.0_f64;

        for p in 0..n {
            let p_row = p * n;

            for q in (p + 1)..n {
                let mag = Magnitude::abs(d[p_row + q]);
                max_off = Float::max(max_off, mag);
                sum_off += mag;
            }
        }

        if !max_off.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        if max_off <= threshold {
            break;
        }

        let sweep_skip = if sweep < 3 {
            0.2 * sum_off / n_sq_f64
        } else {
            0.0
        };

        for p in 0..n {
            let p_row = p * n;

            for q in (p + 1)..n {
                let q_row = q * n;
                let apq = d[p_row + q];
                let abs_apq = Magnitude::abs(apq);

                if abs_apq == 0.0 {
                    continue;
                }

                if sweep < 3 && abs_apq < sweep_skip {
                    continue;
                }

                let app = d[p_row + p];
                let aqq = d[q_row + q];
                let diag_scale = Float::max(Magnitude::abs(app), Magnitude::abs(aqq));

                if sweep >= 3 && abs_apq <= 1e-3 * threshold && abs_apq <= 1e-15 * diag_scale {
                    continue;
                }

                let diff = aqq - app;
                let t = if Magnitude::abs(diff) > JACOBI_ASYMPTOTIC_RATIO * abs_apq {
                    apq / diff
                } else {
                    let tau = diff / (2.0 * apq);
                    let denom = Magnitude::abs(tau) + Float::hypot(1.0, tau);

                    if tau >= 0.0 {
                        1.0 / denom
                    } else {
                        -1.0 / denom
                    }
                };

                let c = 1.0 / Float::hypot(1.0, t);
                let s = t * c;
                let rho = s / (1.0 + c);

                d[p_row + p] = app - t * apq;
                d[q_row + q] = aqq + t * apq;
                d[p_row + q] = 0.0;
                d[q_row + p] = 0.0;

                if s == 0.0 {
                    continue;
                }

                for k in 0..p {
                    let dkp = d[p_row + k];
                    let dkq = d[q_row + k];
                    let new_kp = dkp - s * (dkq + rho * dkp);
                    let new_kq = dkq + s * (dkp - rho * dkq);

                    d[p_row + k] = new_kp;
                    d[k * n + p] = new_kp;
                    d[q_row + k] = new_kq;
                    d[k * n + q] = new_kq;
                }

                for k in (p + 1)..q {
                    let dkp = d[p_row + k];
                    let dkq = d[q_row + k];
                    let new_kp = dkp - s * (dkq + rho * dkp);
                    let new_kq = dkq + s * (dkp - rho * dkq);

                    d[p_row + k] = new_kp;
                    d[k * n + p] = new_kp;
                    d[q_row + k] = new_kq;
                    d[k * n + q] = new_kq;
                }

                for k in (q + 1)..n {
                    let dkp = d[p_row + k];
                    let dkq = d[q_row + k];
                    let new_kp = dkp - s * (dkq + rho * dkp);
                    let new_kq = dkq + s * (dkp - rho * dkq);

                    d[p_row + k] = new_kp;
                    d[k * n + p] = new_kp;
                    d[q_row + k] = new_kq;
                    d[k * n + q] = new_kq;
                }

                let (left, right) = vt.split_at_mut(q_row);
                let vp = &mut left[p_row..p_row + n];
                let vq = &mut right[..n];

                for (xp, xq) in vp.iter_mut().zip(vq.iter_mut()) {
                    let old_p = *xp;
                    let old_q = *xq;
                    *xp = old_p - s * (old_q + rho * old_p);
                    *xq = old_q + s * (old_p - rho * old_q);
                }
            }
        }
    }

    let diag_vals: Vec<f64> = (0..n).map(|i| d[i * n + i]).collect();

    if diag_vals.iter().any(|v| !v.is_finite()) || vt.iter().any(|v| !v.is_finite()) {
        return Err(MeshError::NonFiniteCoordinate);
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| diag_vals[i].total_cmp(&diag_vals[j]));

    let evals: Vec<f64> = order.iter().map(|&i| diag_vals[i]).collect();
    let mut vt_sorted = Vec::with_capacity(n * n);

    for &orig_mode in &order {
        vt_sorted.extend_from_slice(&vt[orig_mode * n..(orig_mode + 1) * n]);
    }

    Ok((evals, vt_sorted))
}

fn unpack_mode_columns(n: usize, mode_major: &[f64]) -> Vec<Vec<f64>> {
    let mut vecs = vec![vec![0.0_f64; n]; n];

    for mode in 0..n {
        let mode_slice = &mode_major[mode * n..(mode + 1) * n];

        for (row, &val) in mode_slice.iter().enumerate() {
            vecs[row][mode] = val;
        }
    }

    vecs
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use thaum::{Elementary, Magnitude};

    use super::{
        CooBuilder, LobpcgOptions, SparseCsrMatrix, SpdPreconditioner, jacobi_symmetric_eigen,
        solve_generalized_spd_eigen, solve_generalized_spd_lobpcg, solve_spd_cg, solve_spd_pcg,
        symmetric_tridiag_eigen,
    };
    use crate::mesh::MeshError;

    #[test]
    fn from_triplets_merges_duplicates_and_sorts_columns() {
        let triplets = [
            (0, 2, 1.5),
            (0, 0, 2.0),
            (0, 2, 0.5),
            (1, 1, -3.0),
            (0, 0, 1.0),
            (2, 1, 0.0),
        ];

        let m = SparseCsrMatrix::from_triplets(3, 3, triplets).unwrap();

        assert_eq!(m.nrows(), 3);
        assert_eq!(m.ncols(), 3);
        assert_eq!(m.nnz(), 4);
        assert_eq!(m.row_ptr(), &[0, 2, 3, 4]);
        assert_eq!(m.col_idx(), &[0, 2, 1, 1]);
        assert_eq!(m.values(), &[3.0, 2.0, -3.0, 0.0]);
        assert_eq!(m.get(0, 0), 3.0);
        assert_eq!(m.get(0, 1), 0.0);
        assert_eq!(m.get(0, 2), 2.0);
        assert_eq!(m.get(9, 9), 0.0);
        assert_eq!(m.diagonal(), vec![3.0, -3.0, 0.0]);
        assert_eq!(m.row_entries(99).count(), 0);
        assert_eq!(m.max_abs_entry(), 3.0);

        let pruned = m.prune_zeros(0.0);
        assert_eq!(pruned.nnz(), 3);
        assert_eq!(pruned.get(2, 1), 0.0);

        let frob = m.frobenius_norm();
        assert!(Magnitude::abs(frob - Elementary::sqrt(9.0 + 4.0 + 9.0)) < 1e-14);
    }

    #[test]
    fn from_triplets_validates_bounds_and_finiteness() {
        assert_eq!(
            SparseCsrMatrix::from_triplets(2, 2, [(0, 0, f64::NAN)]),
            Err(MeshError::NonFiniteCoordinate)
        );
        assert_eq!(
            SparseCsrMatrix::from_triplets(2, 2, [(0, 0, f64::INFINITY)]),
            Err(MeshError::NonFiniteCoordinate)
        );
        assert_eq!(
            SparseCsrMatrix::from_triplets(2, 3, [(2, 0, 1.0)]),
            Err(MeshError::InvalidVertexIndex {
                index: 2,
                vertex_count: 2,
            })
        );
        assert_eq!(
            SparseCsrMatrix::from_triplets(2, 3, [(0, 3, 1.0)]),
            Err(MeshError::InvalidVertexIndex {
                index: 3,
                vertex_count: 3,
            })
        );
    }

    #[test]
    fn coo_builder_local_matrix_and_matvec_transpose_roundtrip() {
        let mut builder = CooBuilder::with_capacity(4, 4, 16);
        let local = [2.0, -1.0, -1.0, 2.0];

        builder.add_local_matrix(&[0, 1], &local);
        builder.add_local_matrix(&[1, 2], &local);
        builder.add_local_matrix(&[2, 3], &local);
        builder.add(0, 3, 0.25);

        let a = builder.build().unwrap();
        let x = [1.0, 2.0, 3.0, 4.0];

        let ax = a.matvec(&x).unwrap();
        let at = a.transpose();
        let at_y = a.matvec_transpose(&ax).unwrap();
        let at_explicit_y = at.matvec(&ax).unwrap();

        assert_eq!(at.transpose(), a);

        for (lhs, rhs) in at_y.iter().zip(at_explicit_y.iter()) {
            assert!(Magnitude::abs(lhs - rhs) < 1e-14);
        }
    }

    #[test]
    fn matmat_add_scaled_and_submatrix_match_dense() {
        let a = SparseCsrMatrix::from_triplets(
            2,
            3,
            [(0, 0, 1.0), (0, 2, -2.0), (1, 1, 3.0), (1, 2, 4.0)],
        )
        .unwrap();
        let b = SparseCsrMatrix::from_triplets(
            3,
            2,
            [
                (0, 0, 2.0),
                (0, 1, 1.0),
                (1, 1, -1.0),
                (2, 0, 1.0),
                (2, 1, 0.5),
            ],
        )
        .unwrap();

        let prod = a.matmat(&b).unwrap();

        assert_eq!(prod.to_dense(), vec![vec![0.0, 0.0], vec![4.0, -1.0]]);
        assert_eq!(prod.nnz(), 2);

        let id = SparseCsrMatrix::identity(2);
        let comb = prod.add_scaled(2.0, &id, -1.0).unwrap();

        assert_eq!(comb.to_dense(), vec![vec![-1.0, 0.0], vec![8.0, -3.0]]);

        let sub = a.extract_submatrix(&[1, 0], &[2, 0, 2]).unwrap();

        assert_eq!(
            sub.to_dense(),
            vec![vec![4.0, 0.0, 4.0], vec![-2.0, 1.0, -2.0]]
        );
    }

    #[test]
    fn dirichlet_elimination_and_spd_cg_solve_1d_poisson() {
        let n = 12;
        let mut builder = CooBuilder::new(n, n);

        for e in 0..(n - 1) {
            builder.add_local_matrix(&[e, e + 1], &[1.0, -1.0, -1.0, 1.0]);
        }

        let k = builder.build().unwrap();
        let mut rhs = vec![1.0; n];
        let k_bc = k
            .apply_homogeneous_dirichlet(&mut rhs, &[0, n - 1])
            .unwrap();

        assert_eq!(k_bc, k_bc.transpose());
        assert_eq!(rhs[0], 0.0);
        assert_eq!(rhs[n - 1], 0.0);
        assert_eq!(k_bc.get(0, 0), 1.0);
        assert_eq!(k_bc.get(0, 1), 0.0);
        assert_eq!(k_bc.get(1, 0), 0.0);

        let (u, report) = solve_spd_cg(&k_bc, &rhs, 1e-13, 200).unwrap();

        assert!(report.converged);
        assert!(report.residual_norm < 1e-12);
        assert!(Magnitude::abs(u[0]) < 1e-15);
        assert!(Magnitude::abs(u[n - 1]) < 1e-15);

        let check_rhs = k_bc.matvec(&u).unwrap();

        for (lhs, rhs_val) in check_rhs.iter().zip(rhs.iter()) {
            assert!(Magnitude::abs(lhs - rhs_val) < 1e-12);
        }

        let (u_zero, zero_report) = solve_spd_cg(&k_bc, &vec![0.0; n], 1e-12, 10).unwrap();

        assert_eq!(zero_report.iterations, 0);
        assert_eq!(zero_report.residual_norm, 0.0);
        assert!(zero_report.converged);
        assert!(u_zero.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn jacobi_and_generalized_eigen_recover_exact_modes() {
        let sym = vec![
            vec![4.0, 1.0, -2.0, 2.0],
            vec![1.0, 2.0, 0.0, 1.0],
            vec![-2.0, 0.0, 3.0, -2.0],
            vec![2.0, 1.0, -2.0, -1.0],
        ];

        let (evals, vecs) = jacobi_symmetric_eigen(&sym, 100, 1e-13).unwrap();

        for m in 0..4 {
            if m > 0 {
                assert!(evals[m] >= evals[m - 1]);
            }

            for i in 0..4 {
                let mut av_i = 0.0;

                for j in 0..4 {
                    av_i += sym[i][j] * vecs[j][m];
                }

                assert!(Magnitude::abs(av_i - evals[m] * vecs[i][m]) < 1e-12);
            }

            for k in 0..4 {
                let dot_mk: f64 = (0..4).map(|i| vecs[i][m] * vecs[i][k]).sum();
                let expected = if m == k { 1.0 } else { 0.0 };

                assert!(Magnitude::abs(dot_mk - expected) < 1e-12);
            }
        }

        // Generalized SPD problem A x = lambda B x with singular semi-definite A (zero mode)
        // and dense SPD mass matrix B (mimicking Nedelec curl-curl Maxwell eigenmodes).
        let a = SparseCsrMatrix::from_triplets(
            3,
            3,
            [
                (0, 0, 2.0),
                (0, 1, -2.0),
                (1, 0, -2.0),
                (1, 1, 5.0),
                (1, 2, -3.0),
                (2, 1, -3.0),
                (2, 2, 3.0),
            ],
        )
        .unwrap();
        let b = SparseCsrMatrix::from_triplets(
            3,
            3,
            [
                (0, 0, 4.0),
                (0, 1, 1.0),
                (1, 0, 1.0),
                (1, 1, 3.0),
                (1, 2, 0.5),
                (2, 1, 0.5),
                (2, 2, 2.0),
            ],
        )
        .unwrap();

        let (gen_evals, gen_vecs) = solve_generalized_spd_eigen(&a, &b, 1e-13).unwrap();

        assert!(Magnitude::abs(gen_evals[0]) < 1e-12);
        assert!(gen_evals[1] > 0.0);
        assert!(gen_evals[2] >= gen_evals[1]);

        let mode_vecs: Vec<Vec<f64>> = (0..3)
            .map(|m| gen_vecs.iter().map(|row| row[m]).collect())
            .collect();

        for (m, x_m) in mode_vecs.iter().enumerate() {
            let ax = a.matvec(x_m).unwrap();
            let bx = b.matvec(x_m).unwrap();

            for i in 0..3 {
                assert!(Magnitude::abs(ax[i] - gen_evals[m] * bx[i]) < 1e-11);
            }

            for (k, x_k) in mode_vecs.iter().enumerate() {
                let b_inner: f64 = x_k.iter().zip(bx.iter()).map(|(&u, &v)| u * v).sum();
                let expected = if m == k { 1.0 } else { 0.0 };

                assert!(Magnitude::abs(b_inner - expected) < 1e-11);
            }
        }
    }

    #[test]
    fn edge_cases_empty_extreme_scales_and_errors() {
        let empty = SparseCsrMatrix::zeros(0, 0);

        assert_eq!(empty.nrows(), 0);
        assert_eq!(empty.ncols(), 0);
        assert_eq!(empty.nnz(), 0);
        assert_eq!(empty.row_ptr(), &[0]);
        assert_eq!(empty.max_abs_entry(), 0.0);
        assert_eq!(empty.frobenius_norm(), 0.0);
        assert_eq!(empty.diagonal(), Vec::<f64>::new());
        assert_eq!(empty.transpose(), empty);
        assert_eq!(empty.to_dense(), Vec::<Vec<f64>>::new());

        let (x_empty, rep_empty) = solve_spd_cg(&empty, &[], 1e-12, 10).unwrap();

        assert!(x_empty.is_empty());
        assert!(rep_empty.converged);
        assert_eq!(rep_empty.iterations, 0);

        let (ev_empty, vec_empty) = jacobi_symmetric_eigen(&[], 10, 1e-12).unwrap();

        assert!(ev_empty.is_empty());
        assert!(vec_empty.is_empty());

        let (gev_empty, gvec_empty) = solve_generalized_spd_eigen(&empty, &empty, 1e-12).unwrap();

        assert!(gev_empty.is_empty());
        assert!(gvec_empty.is_empty());

        // Overflow/underflow-safe Frobenius norm.
        let huge = SparseCsrMatrix::from_triplets(2, 2, [(0, 0, 3e200), (1, 1, 4e200)]).unwrap();
        let tiny = SparseCsrMatrix::from_triplets(2, 2, [(0, 0, 3e-200), (1, 1, 4e-200)]).unwrap();

        assert!(Magnitude::abs(huge.frobenius_norm() - 5e200) < 1e186);
        assert!(Magnitude::abs(tiny.frobenius_norm() - 5e-200) < 1e-214);

        // Overflow on duplicate sum in from_triplets.
        assert_eq!(
            SparseCsrMatrix::from_triplets(1, 1, [(0, 0, f64::MAX), (0, 0, f64::MAX)]),
            Err(MeshError::NonFiniteCoordinate)
        );

        // NaN tolerance in prune_zeros preserves matrix unchanged.
        let id = SparseCsrMatrix::identity(3);
        assert_eq!(id.prune_zeros(f64::NAN), id);

        // Exact zero cancellation in add_scaled.
        let diff = id.add_scaled(1.0, &id, -1.0).unwrap();
        assert_eq!(diff, SparseCsrMatrix::zeros(3, 3));

        // Atomic Dirichlet error: rhs untouched when a DOF is out of bounds.
        let mut rhs = vec![1.0, 2.0, 3.0];
        let err = id.apply_homogeneous_dirichlet(&mut rhs, &[0, 99]);

        assert_eq!(
            err,
            Err(MeshError::InvalidVertexIndex {
                index: 99,
                vertex_count: 3,
            })
        );
        assert_eq!(rhs, vec![1.0, 2.0, 3.0]);

        // Duplicate Dirichlet DOFs still set diagonal to 1.0 once.
        let bc = id.apply_homogeneous_dirichlet(&mut rhs, &[1, 1]).unwrap();
        assert_eq!(bc.get(1, 1), 1.0);
        assert_eq!(rhs, vec![1.0, 0.0, 3.0]);
    }

    #[test]
    fn cg_si_scaling_and_non_spd_rejection() {
        let eps0 = 8.854_187_812_8e-12;
        let k = SparseCsrMatrix::from_triplets(
            3,
            3,
            [
                (0, 0, 2.0 * eps0),
                (0, 1, -eps0),
                (1, 0, -eps0),
                (1, 1, 2.0 * eps0),
                (1, 2, -eps0),
                (2, 1, -eps0),
                (2, 2, 2.0 * eps0),
            ],
        )
        .unwrap();
        let x_true = [1.0, 2.5, -0.75];
        let b = k.matvec(&x_true).unwrap();

        let (x, report) = solve_spd_cg(&k, &b, 1e-13, 50).unwrap();

        assert!(report.converged);

        for (got, expected) in x.iter().zip(x_true.iter()) {
            assert!(Magnitude::abs(got - expected) < 1e-11);
        }

        // Non-SPD matrix with positive diagonal but negative eigenvalue (indefinite).
        let indef = SparseCsrMatrix::from_triplets(
            2,
            2,
            [(0, 0, 1.0), (0, 1, 3.0), (1, 0, 3.0), (1, 1, 1.0)],
        )
        .unwrap();

        assert!(matches!(
            solve_spd_cg(&indef, &[1.0, -1.0], 1e-12, 20),
            Err(MeshError::DegenerateCell { .. })
        ));

        // Rank-deficient B rejected by generalized SPD eigensolver (even with sqrt(7)^2 rounding).
        let singular_b = SparseCsrMatrix::from_triplets(
            2,
            2,
            [(0, 0, 7.0), (0, 1, 7.0), (1, 0, 7.0), (1, 1, 7.0)],
        )
        .unwrap();

        assert!(matches!(
            solve_generalized_spd_eigen(&SparseCsrMatrix::identity(2), &singular_b, 1e-12),
            Err(MeshError::DegenerateCell { cell_index: 1 })
        ));
    }

    #[test]
    fn jacobi_degenerate_eigenvalues_and_sturm_liouville_generalized_modes() {
        // Repeated eigenvalue 5.0 (multiplicity 3) and -2.0 (multiplicity 1) rotated by Householder.
        let n = 4;
        let v = [0.5, -0.5, 0.5, 0.5];
        let d_true = [-2.0, 5.0, 5.0, 5.0];
        let mut q = vec![vec![0.0; n]; n];

        for i in 0..n {
            for j in 0..n {
                let delta = if i == j { 1.0 } else { 0.0 };
                q[i][j] = delta - 2.0 * v[i] * v[j];
            }
        }

        let mut mat = vec![vec![0.0; n]; n];

        for i in 0..n {
            for j in 0..n {
                mat[i][j] = (0..n).map(|k| q[i][k] * d_true[k] * q[j][k]).sum();
            }
        }

        let (evals, vecs) = jacobi_symmetric_eigen(&mat, 100, 1e-14).unwrap();

        for (got, expected) in evals.iter().zip(d_true.iter()) {
            assert!(Magnitude::abs(got - expected) < 1e-12);
        }

        for m in 0..n {
            for k in 0..n {
                let ip: f64 = vecs.iter().map(|row| row[m] * row[k]).sum();
                let expected = if m == k { 1.0 } else { 0.0 };
                assert!(Magnitude::abs(ip - expected) < 1e-12);
            }
        }

        // 1D P1 FEM Sturm-Liouville -u'' = lambda u on [0, 1] with homogeneous Dirichlet BCs:
        // K_e = (1/h) [[1, -1], [-1, 1]], M_e = (h/6) [[2, 1], [1, 2]].
        let elems = 20;
        let nodes = elems + 1;
        let h = 1.0 / (elems as f64);

        let mut kb = CooBuilder::new(nodes, nodes);
        let mut mb = CooBuilder::new(nodes, nodes);
        let k_loc = [1.0 / h, -1.0 / h, -1.0 / h, 1.0 / h];
        let m_loc = [h / 3.0, h / 6.0, h / 6.0, h / 3.0];

        for e in 0..elems {
            kb.add_local_matrix(&[e, e + 1], &k_loc);
            mb.add_local_matrix(&[e, e + 1], &m_loc);
        }

        let k_full = kb.build().unwrap();
        let m_full = mb.build().unwrap();
        let free: Vec<usize> = (1..(nodes - 1)).collect();

        let k_ff = k_full.extract_submatrix(&free, &free).unwrap();
        let m_ff = m_full.extract_submatrix(&free, &free).unwrap();

        let (sl_evals, sl_vecs) = solve_generalized_spd_eigen(&k_ff, &m_ff, 1e-12).unwrap();

        // Fundamental mode lambda_1 -> pi^2 ≈ 9.8696044 (O(h^2) FEM accuracy ~ 0.02%).
        let pi_sq = core::f64::consts::PI * core::f64::consts::PI;

        assert!(Magnitude::abs(sl_evals[0] - pi_sq) / pi_sq < 3e-3);
        assert!(Magnitude::abs(sl_evals[1] - 4.0 * pi_sq) / (4.0 * pi_sq) < 1e-2);

        // Exact residual check A x_m = lambda_m B x_m for all 19 interior modes.
        let nf = free.len();

        for mode in 0..nf {
            let x_m: Vec<f64> = sl_vecs.iter().map(|row| row[mode]).collect();
            let ax = k_ff.matvec(&x_m).unwrap();
            let bx = m_ff.matvec(&x_m).unwrap();

            for i in 0..nf {
                assert!(Magnitude::abs(ax[i] - sl_evals[mode] * bx[i]) < 1e-9);
            }
        }
    }

    #[test]
    fn pcg_ssor_and_ic0_converge_and_stabilize_non_m_matrices() {
        // 1. 1D Poisson n = 40: IC(0) on a tridiagonal matrix is exact Cholesky (1 iteration!).
        let n = 40;
        let mut builder = CooBuilder::new(n, n);

        for e in 0..(n - 1) {
            builder.add_local_matrix(&[e, e + 1], &[1.0, -1.0, -1.0, 1.0]);
        }

        let k = builder.build().unwrap();
        let mut rhs = vec![1.0; n];
        let k_bc = k
            .apply_homogeneous_dirichlet(&mut rhs, &[0, n - 1])
            .unwrap();

        let (u_jac, rep_jac) = solve_spd_cg(&k_bc, &rhs, 1e-13, 500).unwrap();
        let (u_ssor, rep_ssor) = solve_spd_pcg(
            &k_bc,
            &rhs,
            SpdPreconditioner::Ssor { omega: 1.5 },
            1e-13,
            500,
        )
        .unwrap();
        let (u_ic0, rep_ic0) =
            solve_spd_pcg(&k_bc, &rhs, SpdPreconditioner::Ic0, 1e-13, 500).unwrap();

        assert!(rep_jac.converged);
        assert!(rep_ssor.converged);
        assert!(rep_ic0.converged);
        assert!(rep_ssor.iterations < rep_jac.iterations);
        assert!(
            rep_ic0.iterations <= 2,
            "IC(0) on tridiagonal 1D Poisson should be exact in <= 2 iters, got {}",
            rep_ic0.iterations
        );

        for i in 0..n {
            assert!(Magnitude::abs(u_ssor[i] - u_jac[i]) < 1e-10);
            assert!(Magnitude::abs(u_ic0[i] - u_jac[i]) < 1e-10);
        }

        // 2. Strictly SPD non-M-matrix 4-cycle where unshifted IC(0) hits negative pivot at row 3
        //    (eigenvalues 1 +/- sqrt(2)*0.68 > 0.038, unshifted L_33^2 = -2.768 < 0).
        let a_val = 0.68;
        let non_m = SparseCsrMatrix::from_triplets(
            4,
            4,
            [
                (0, 0, 1.0),
                (0, 1, a_val),
                (0, 3, -a_val),
                (1, 0, a_val),
                (1, 1, 1.0),
                (1, 2, a_val),
                (2, 1, a_val),
                (2, 2, 1.0),
                (2, 3, a_val),
                (3, 0, -a_val),
                (3, 2, a_val),
                (3, 3, 1.0),
            ],
        )
        .unwrap();
        let x_true = [1.0, -2.0, 0.5, 1.25];
        let b = non_m.matvec(&x_true).unwrap();

        let (x_ic0, rep) = solve_spd_pcg(&non_m, &b, SpdPreconditioner::Ic0, 1e-13, 100).unwrap();

        assert!(rep.converged);

        for (got, expected) in x_ic0.iter().zip(x_true.iter()) {
            assert!(Magnitude::abs(got - expected) < 1e-11);
        }

        // 3. Invalid SSOR omega parameters rejected cleanly.
        assert_eq!(
            solve_spd_pcg(
                &non_m,
                &b,
                SpdPreconditioner::Ssor { omega: 0.0 },
                1e-12,
                10
            ),
            Err(MeshError::NonPositiveSpacing)
        );
        assert_eq!(
            solve_spd_pcg(
                &non_m,
                &b,
                SpdPreconditioner::Ssor { omega: 2.0 },
                1e-12,
                10
            ),
            Err(MeshError::NonPositiveSpacing)
        );
        assert_eq!(
            solve_spd_pcg(
                &non_m,
                &b,
                SpdPreconditioner::Ssor { omega: f64::NAN },
                1e-12,
                10
            ),
            Err(MeshError::NonFiniteCoordinate)
        );
    }

    #[test]
    fn symmetric_tridiag_eigen_matches_jacobi_and_handles_extreme_scales() {
        let sym = vec![
            vec![4.0, 1.0, -2.0, 2.0],
            vec![1.0, 2.0, 0.0, 1.0],
            vec![-2.0, 0.0, 3.0, -2.0],
            vec![2.0, 1.0, -2.0, -1.0],
        ];

        let (ev_j, _) = jacobi_symmetric_eigen(&sym, 100, 1e-14).unwrap();
        let (ev_h, vecs_h) = symmetric_tridiag_eigen(&sym).unwrap();

        for (got, expected) in ev_h.iter().zip(ev_j.iter()) {
            assert!(Magnitude::abs(got - expected) < 1e-12);
        }

        for m in 0..4 {
            for i in 0..4 {
                let av: f64 = (0..4).map(|j| sym[i][j] * vecs_h[j][m]).sum();
                assert!(Magnitude::abs(av - ev_h[m] * vecs_h[i][m]) < 1e-12);
            }

            for k in 0..4 {
                let ip: f64 = (0..4).map(|i| vecs_h[i][m] * vecs_h[i][k]).sum();
                let expected = if m == k { 1.0 } else { 0.0 };
                assert!(Magnitude::abs(ip - expected) < 1e-12);
            }
        }

        // Extreme scaling (1e200 and 1e-200) must not overflow or underflow.
        for scale in [1e200_f64, 1e-200_f64] {
            let mat = vec![vec![3.0 * scale, scale], vec![scale, 3.0 * scale]];
            let (ev, _) = symmetric_tridiag_eigen(&mat).unwrap();

            assert!(Magnitude::abs(ev[0] - 2.0 * scale) <= 1e-13 * scale);
            assert!(Magnitude::abs(ev[1] - 4.0 * scale) <= 1e-13 * scale);
        }
    }

    #[test]
    fn lobpcg_recovers_generalized_eigenmodes_across_preconditioners_and_scales() {
        // 1D P1 Sturm-Liouville generalized eigenproblem (39 interior DOFs).
        let elems = 40;
        let nodes = elems + 1;
        let h = 1.0 / (elems as f64);

        let mut kb = CooBuilder::new(nodes, nodes);
        let mut mb = CooBuilder::new(nodes, nodes);
        let k_loc = [1.0 / h, -1.0 / h, -1.0 / h, 1.0 / h];
        let m_loc = [h / 3.0, h / 6.0, h / 6.0, h / 3.0];

        for e in 0..elems {
            kb.add_local_matrix(&[e, e + 1], &k_loc);
            mb.add_local_matrix(&[e, e + 1], &m_loc);
        }

        let k_full = kb.build().unwrap();
        let m_full = mb.build().unwrap();
        let free: Vec<usize> = (1..(nodes - 1)).collect();

        let k_ff = k_full.extract_submatrix(&free, &free).unwrap();
        let m_ff = m_full.extract_submatrix(&free, &free).unwrap();
        let (dense_evals, _) = solve_generalized_spd_eigen(&k_ff, &m_ff, 1e-13).unwrap();

        let num_modes = 5;

        for prec in [
            Some(SpdPreconditioner::Ic0),
            Some(SpdPreconditioner::Ssor { omega: 1.3 }),
            Some(SpdPreconditioner::Jacobi),
            None,
        ] {
            let mut opts = LobpcgOptions::new(num_modes);
            opts.tol = 1e-13;
            opts.max_iters = 500;
            opts.preconditioner = prec;

            let (evals, evecs, report) = solve_generalized_spd_lobpcg(&k_ff, &m_ff, &opts).unwrap();

            assert!(
                report.converged,
                "LOBPCG failed to converge with prec={prec:?}: max_rel={}",
                report.max_relative_residual
            );
            assert_eq!(evals.len(), num_modes);
            assert_eq!(evecs.len(), free.len());

            for m in 0..num_modes {
                let rel_ev = Magnitude::abs(evals[m] - dense_evals[m]) / dense_evals[m];
                assert!(
                    rel_ev < 1e-11,
                    "mode {m} eigenvalue mismatch with prec={prec:?}: got {}, expected {}",
                    evals[m],
                    dense_evals[m]
                );
                assert!(
                    report.residual_norms[m] < 1e-11,
                    "mode {m} residual {} >= 1e-11 (prec={prec:?})",
                    report.residual_norms[m]
                );
            }

            // Check B-orthonormality X^T M X = I.
            let cols: Vec<Vec<f64>> = (0..num_modes)
                .map(|m| evecs.iter().map(|row| row[m]).collect())
                .collect();

            for (i, col_i) in cols.iter().enumerate() {
                let bxi = m_ff.matvec(col_i).unwrap();

                for (j, col_j) in cols.iter().enumerate() {
                    let ip: f64 = col_j.iter().zip(bxi.iter()).map(|(&u, &v)| u * v).sum();
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!(Magnitude::abs(ip - expected) < 1e-11);
                }
            }
        }

        // Singular A with zero mode and k == n (full subspace in 1 shot).
        let a_sing = SparseCsrMatrix::from_triplets(
            3,
            3,
            [
                (0, 0, 2.0),
                (0, 1, -2.0),
                (1, 0, -2.0),
                (1, 1, 5.0),
                (1, 2, -3.0),
                (2, 1, -3.0),
                (2, 2, 3.0),
            ],
        )
        .unwrap();
        let b_spd = SparseCsrMatrix::from_triplets(
            3,
            3,
            [
                (0, 0, 4.0),
                (0, 1, 1.0),
                (1, 0, 1.0),
                (1, 1, 3.0),
                (1, 2, 0.5),
                (2, 1, 0.5),
                (2, 2, 2.0),
            ],
        )
        .unwrap();

        let (dense_ev, _) = solve_generalized_spd_eigen(&a_sing, &b_spd, 1e-13).unwrap();
        let (lob_ev, _, lob_rep) =
            solve_generalized_spd_lobpcg(&a_sing, &b_spd, &LobpcgOptions::new(3)).unwrap();

        assert!(lob_rep.converged);

        for (got, expected) in lob_ev.iter().zip(dense_ev.iter()) {
            assert!(Magnitude::abs(got - expected) < 1e-12);
        }

        // Error checks: k > n and singular B.
        assert_eq!(
            solve_generalized_spd_lobpcg(&a_sing, &b_spd, &LobpcgOptions::new(4)),
            Err(MeshError::FieldLengthMismatch {
                expected: 3,
                actual: 4,
            })
        );

        let singular_b = SparseCsrMatrix::from_triplets(
            2,
            2,
            [(0, 0, 7.0), (0, 1, 7.0), (1, 0, 7.0), (1, 1, 7.0)],
        )
        .unwrap();
        assert!(matches!(
            solve_generalized_spd_lobpcg(
                &SparseCsrMatrix::identity(2),
                &singular_b,
                &LobpcgOptions::new(1)
            ),
            Err(MeshError::DegenerateCell { .. })
        ));
    }
}
