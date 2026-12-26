//! Pure-Rust compressed sparse row (CSR) linear algebra, COO triplet assembly, Dirichlet
//! elimination, Jacobi-preconditioned Conjugate Gradient, and symmetric / generalized SPD
//! eigensolvers for finite-element discretizations.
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

/// Default maximum cyclic Jacobi sweeps used by [`solve_generalized_spd_eigen`].
const DEFAULT_JACOBI_SWEEPS: usize = 128;

/// Threshold above which `diff / (2 * a_pq)` switches to its asymptotic expansion `a_pq / diff`
/// to prevent intermediate overflow in Jacobi Givens rotations.
const JACOBI_ASYMPTOTIC_RATIO: f64 = 1e150;

/// Relative Cholesky diagonal pivot tolerance catching rank-deficient matrices up to floating-point
/// rounding noise while remaining scale-invariant across physical SI magnitudes.
const CHOLESKY_PIVOT_REL_TOL: f64 = 8.0 * f64::EPSILON;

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
    /// Duplicate `(row, col)` entries are summed in stable insertion order and column indices
    /// within each row are sorted strictly ascending.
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
        let iter = triplets.into_iter();
        let (lower_bound, _) = iter.size_hint();

        let mut raw = Vec::with_capacity(lower_bound);
        let mut row_counts = vec![0_usize; nrows];

        for (row, col, val) in iter {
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
            raw.push((row, col, val));
        }

        let mut offsets = vec![0_usize; nrows + 1];

        for r in 0..nrows {
            offsets[r + 1] = offsets[r] + row_counts[r];
        }

        let mut cursor = offsets[..nrows].to_vec();
        let mut buckets = vec![(0_usize, 0.0_f64); raw.len()];

        for (row, col, val) in raw {
            let pos = cursor[row];
            buckets[pos] = (col, val);
            cursor[row] = pos + 1;
        }

        let mut row_ptr = Vec::with_capacity(nrows + 1);
        row_ptr.push(0);

        let mut col_idx = Vec::with_capacity(buckets.len());
        let mut values = Vec::with_capacity(buckets.len());

        for r in 0..nrows {
            let slice = &mut buckets[offsets[r]..offsets[r + 1]];

            if !slice.is_empty() {
                slice.sort_by_key(|&(col, _)| col);

                let mut cur_col = slice[0].0;
                let mut cur_val = slice[0].1;

                for &(col, val) in &slice[1..] {
                    if col == cur_col {
                        cur_val += val;

                        if !cur_val.is_finite() {
                            return Err(MeshError::NonFiniteCoordinate);
                        }
                    } else {
                        col_idx.push(cur_col);
                        values.push(cur_val);
                        cur_col = col;
                        cur_val = val;
                    }
                }

                col_idx.push(cur_col);
                values.push(cur_val);
            }

            row_ptr.push(col_idx.len());
        }

        col_idx.shrink_to_fit();
        values.shrink_to_fit();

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

    /// Extract the main diagonal vector of length `min(nrows, ncols)`.
    pub fn diagonal(&self) -> Vec<f64> {
        let n = self.nrows.min(self.ncols);

        (0..n).map(|i| self.get(i, i)).collect()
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
        SparseCsrMatrix::from_triplets(self.nrows, self.ncols, self.triplets)
    }
}

/// Convergence report returned by [`solve_spd_cg`].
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

/// Solve a symmetric positive-definite sparse linear system `A x = b` using Jacobi-preconditioned
/// Conjugate Gradient.
///
/// Convergence is checked against the scale-invariant relative residual threshold
/// `‖b - A x‖₂ <= tol * ‖b‖₂` and verified against the recomputed true residual to guard against
/// recursive rounding drift. A zero right-hand side returns the zero vector in `0` iterations.
///
/// # Errors
///
/// Returns:
/// - [`MeshError::FieldLengthMismatch`] if `a` is not square or `b.len() != a.nrows()`,
/// - [`MeshError::NonFiniteCoordinate`] if `tol`, any entry of `b`, or any iterate becomes
///   non-finite,
/// - [`MeshError::NonPositiveSpacing`] if `tol <= 0.0`,
/// - [`MeshError::DegenerateCell`] if `a` has a non-positive diagonal entry or encounters a
///   non-positive curvature `pᵀ A p <= 0`, indicating `a` is not symmetric positive definite.
pub fn solve_spd_cg(
    a: &SparseCsrMatrix,
    b: &[f64],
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

    let diag = a.diagonal();
    let mut inv_diag = Vec::with_capacity(n);

    for (i, &d) in diag.iter().enumerate() {
        if !d.is_finite() || d <= 0.0 {
            return Err(MeshError::DegenerateCell { cell_index: i });
        }

        inv_diag.push(1.0 / d);
    }

    let mut b_scaled = Vec::with_capacity(n);

    for &bi in b {
        b_scaled.push(bi / b_norm);
    }

    let mut x = vec![0.0_f64; n];
    let mut r = b_scaled.clone();
    let mut z = vec![0.0_f64; n];
    let mut ap = vec![0.0_f64; n];

    for ((zi, &inv_d), &ri) in z.iter_mut().zip(inv_diag.iter()).zip(r.iter()) {
        *zi = inv_d * ri;
    }

    let mut p = z.clone();
    let mut rz_old = dot(&r, &z);

    if !rz_old.is_finite() || rz_old < 0.0 {
        return Err(MeshError::DegenerateCell { cell_index: 0 });
    }

    for iter in 1..=max_iters {
        matvec_into(a, &p, &mut ap);

        let pap = dot(&p, &ap);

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

        for ((xi, &pi), (ri, &api)) in x.iter_mut().zip(p.iter()).zip(r.iter_mut().zip(ap.iter())) {
            *xi += alpha * pi;
            *ri -= alpha * api;
        }

        let r_norm = vec_norm2(&r);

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

            for ((zi, &inv_d), &ri) in z.iter_mut().zip(inv_diag.iter()).zip(r.iter()) {
                *zi = inv_d * ri;
            }

            p.copy_from_slice(&z);
            rz_old = dot(&r, &z);
            continue;
        }

        for ((zi, &inv_d), &ri) in z.iter_mut().zip(inv_diag.iter()).zip(r.iter()) {
            *zi = inv_d * ri;
        }

        let rz_new = dot(&r, &z);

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
/// standard eigenproblem `(L⁻¹ A L⁻ᵀ) y = λ y`, solves with threshold cyclic Jacobi, and
/// back-transforms `x = L⁻ᵀ y`. Returns `(eigenvalues, eigenvectors)` sorted in ascending
/// eigenvalue order, with `B`-orthonormal generalized eigenvector columns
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

    // Step 1: Solve L W = A column by column.
    let mut w = vec![0.0_f64; n * n];

    for j in 0..n {
        for i in 0..n {
            let mut sum = a_sym[i * n + j];
            let l_row = i * n;

            for k in 0..i {
                sum -= l[l_row + k] * w[k * n + j];
            }

            let val = sum / l[l_row + i];

            if !val.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            w[i * n + j] = val;
        }
    }

    // Step 2: Solve C Lᵀ = W row by row to form C = L⁻¹ A L⁻ᵀ.
    let mut c = vec![0.0_f64; n * n];

    for i in 0..n {
        let c_row = i * n;
        let w_row = i * n;

        for j in 0..n {
            let mut sum = w[w_row + j];
            let l_row = j * n;

            for k in 0..j {
                sum -= l[l_row + k] * c[c_row + k];
            }

            let val = sum / l[l_row + j];

            if !val.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            c[c_row + j] = val;
        }
    }

    // Symmetrize C to eliminate rounding asymmetry from the two triangular solves.
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = f64::midpoint(c[i * n + j], c[j * n + i]);
            c[i * n + j] = avg;
            c[j * n + i] = avg;
        }
    }

    let (evals, y_modes) = jacobi_symmetric_eigen_flat(n, c, DEFAULT_JACOBI_SWEEPS, tol)?;

    // Step 3: Back-transform generalized eigenvectors x_m = L⁻ᵀ y_m.
    let mut x_vecs = vec![vec![0.0_f64; n]; n];
    let mut x_col = vec![0.0_f64; n];

    for mode in 0..n {
        let y_col = &y_modes[mode * n..(mode + 1) * n];

        for i in (0..n).rev() {
            let mut sum = y_col[i];

            for k in (i + 1)..n {
                sum -= l[k * n + i] * x_col[k];
            }

            let val = sum / l[i * n + i];

            if !val.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            x_col[i] = val;
        }

        for (row, &val) in x_col.iter().enumerate() {
            x_vecs[row][mode] = val;
        }
    }

    Ok((evals, x_vecs))
}

// ---------------------------------------------------------------------------
// Internal linear algebra helpers
// ---------------------------------------------------------------------------

#[inline]
fn matvec_into(a: &SparseCsrMatrix, x: &[f64], out: &mut [f64]) {
    for (row, out_val) in out.iter_mut().enumerate() {
        let mut sum = 0.0_f64;

        for (col, val) in a.row_entries(row) {
            sum += val * x[col];
        }

        *out_val = sum;
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (&x, &y)| acc + x * y)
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
        CooBuilder, SparseCsrMatrix, jacobi_symmetric_eigen, solve_generalized_spd_eigen,
        solve_spd_cg,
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
}
