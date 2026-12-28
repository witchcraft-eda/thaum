//! Compressed Sparse Row (CSR) matrix container, COO triplet builder, sparse arithmetic,
//! submatrix extraction, and symmetric Dirichlet boundary elimination.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use thaum::{Elementary, Float, Magnitude};

use crate::mesh::MeshError;

use super::linalg::matvec_into;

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
