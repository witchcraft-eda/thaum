use super::helpers::{
    int_interval, is_zero_scalar, neg_scalar, point_or_entire, split_coeff, unit_interval,
    unit_square_interval, zero_scalar,
};
use super::multi_enclosure::MultiCore;
use crate::{EnclosureScalar, Interval};

impl<F: EnclosureScalar, const V: usize> MultiCore<F, V> {
    pub(super) fn neg(self) -> Self {
        let mut linear = [zero_scalar(); V];
        let mut quad = [[zero_scalar(); V]; V];

        for (i, slot) in linear.iter_mut().enumerate() {
            if !is_zero_scalar(self.linear[i]) {
                *slot = neg_scalar(self.linear[i]);
            }
        }

        for (i, row) in quad.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate().skip(i) {
                if !is_zero_scalar(self.quad[i][j]) {
                    *slot = neg_scalar(self.quad[i][j]);
                }
            }
        }

        Self {
            c0: neg_scalar(self.c0),
            linear,
            quad,
            remainder: -self.remainder,
        }
    }

    pub(super) fn add(self, rhs: Self) -> Self {
        if self.remainder.is_empty() || rhs.remainder.is_empty() {
            return Self::empty();
        }

        let unit = unit_interval::<F>();
        let sq = unit_square_interval::<F>();

        let (c0, d0) = split_coeff(point_or_entire(self.c0) + point_or_entire(rhs.c0));
        let mut rem = self.remainder + rhs.remainder + d0;
        let mut linear = [zero_scalar(); V];
        let mut quad = [[zero_scalar(); V]; V];

        for (i, slot) in linear.iter_mut().enumerate() {
            let az = is_zero_scalar(self.linear[i]);
            let bz = is_zero_scalar(rhs.linear[i]);

            if az && bz {
                continue;
            }

            if az {
                *slot = rhs.linear[i];
                continue;
            }

            if bz {
                *slot = self.linear[i];
                continue;
            }

            let sum = point_or_entire(self.linear[i]) + point_or_entire(rhs.linear[i]);
            let (mid, delta) = split_coeff(sum);
            *slot = mid;
            rem += delta * unit;
        }

        for (i, row) in quad.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate().skip(i) {
                let az = is_zero_scalar(self.quad[i][j]);
                let bz = is_zero_scalar(rhs.quad[i][j]);

                if az && bz {
                    continue;
                }

                if az {
                    *slot = rhs.quad[i][j];
                    continue;
                }

                if bz {
                    *slot = self.quad[i][j];
                    continue;
                }

                let sum = point_or_entire(self.quad[i][j]) + point_or_entire(rhs.quad[i][j]);
                let (mid, delta) = split_coeff(sum);
                *slot = mid;
                rem += delta * if i == j { sq } else { unit };
            }
        }

        Self {
            c0,
            linear,
            quad,
            remainder: rem,
        }
    }

    pub(super) fn sub(self, rhs: Self) -> Self {
        if self.remainder.is_empty() || rhs.remainder.is_empty() {
            return Self::empty();
        }

        let unit = unit_interval::<F>();
        let sq = unit_square_interval::<F>();

        let (c0, d0) = split_coeff(point_or_entire(self.c0) - point_or_entire(rhs.c0));
        let mut rem = self.remainder - rhs.remainder + d0;
        let mut linear = [zero_scalar(); V];
        let mut quad = [[zero_scalar(); V]; V];

        for (i, slot) in linear.iter_mut().enumerate() {
            let az = is_zero_scalar(self.linear[i]);
            let bz = is_zero_scalar(rhs.linear[i]);

            if az && bz {
                continue;
            }

            if bz {
                *slot = self.linear[i];
                continue;
            }

            if az {
                *slot = neg_scalar(rhs.linear[i]);
                continue;
            }

            let diff = point_or_entire(self.linear[i]) - point_or_entire(rhs.linear[i]);
            let (mid, delta) = split_coeff(diff);
            *slot = mid;
            rem += delta * unit;
        }

        for (i, row) in quad.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate().skip(i) {
                let az = is_zero_scalar(self.quad[i][j]);
                let bz = is_zero_scalar(rhs.quad[i][j]);

                if az && bz {
                    continue;
                }

                if bz {
                    *slot = self.quad[i][j];
                    continue;
                }

                if az {
                    *slot = neg_scalar(rhs.quad[i][j]);
                    continue;
                }

                let diff = point_or_entire(self.quad[i][j]) - point_or_entire(rhs.quad[i][j]);
                let (mid, delta) = split_coeff(diff);
                *slot = mid;
                rem += delta * if i == j { sq } else { unit };
            }
        }

        Self {
            c0,
            linear,
            quad,
            remainder: rem,
        }
    }

    pub(super) fn scale_interval(self, factor: Interval<F>) -> Self {
        if self.remainder.is_empty() || factor.is_empty() {
            return Self::empty();
        }

        let unit = unit_interval::<F>();
        let sq = unit_square_interval::<F>();

        let (c0, d0) = split_coeff(point_or_entire(self.c0) * factor);
        let mut rem = self.remainder * factor + d0;
        let mut linear = [zero_scalar(); V];
        let mut quad = [[zero_scalar(); V]; V];

        for (i, slot) in linear.iter_mut().enumerate() {
            if is_zero_scalar(self.linear[i]) {
                continue;
            }

            let prod = point_or_entire(self.linear[i]) * factor;
            let (mid, delta) = split_coeff(prod);
            *slot = mid;
            rem += delta * unit;
        }

        for (i, row) in quad.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate().skip(i) {
                if is_zero_scalar(self.quad[i][j]) {
                    continue;
                }

                let prod = point_or_entire(self.quad[i][j]) * factor;
                let (mid, delta) = split_coeff(prod);
                *slot = mid;
                rem += delta * if i == j { sq } else { unit };
            }
        }

        Self {
            c0,
            linear,
            quad,
            remainder: rem,
        }
    }

    pub(super) fn mul(self, rhs: Self) -> Self {
        if self.remainder.is_empty() || rhs.remainder.is_empty() {
            return Self::empty();
        }

        let unit = unit_interval::<F>();
        let sq = unit_square_interval::<F>();

        let a0_nz = !is_zero_scalar(self.c0);
        let b0_nz = !is_zero_scalar(rhs.c0);
        let a0 = if a0_nz {
            point_or_entire(self.c0)
        } else {
            Interval::ZERO
        };
        let b0 = if b0_nz {
            point_or_entire(rhs.c0)
        } else {
            Interval::ZERO
        };

        // O(V^2) sparsity scan into stack-resident flags/indices.
        let mut a_lin_nz = [false; V];
        let mut b_lin_nz = [false; V];
        let mut a_lin_iv = [Interval::<F>::ZERO; V];
        let mut b_lin_iv = [Interval::<F>::ZERO; V];
        let mut a_has_lin = false;
        let mut b_has_lin = false;
        let mut a_lin_max_p1 = 0usize;
        let mut b_lin_max_p1 = 0usize;

        for i in 0..V {
            if !is_zero_scalar(self.linear[i]) {
                a_lin_nz[i] = true;
                a_lin_iv[i] = point_or_entire(self.linear[i]);
                a_has_lin = true;
                a_lin_max_p1 = i + 1;
            }

            if !is_zero_scalar(rhs.linear[i]) {
                b_lin_nz[i] = true;
                b_lin_iv[i] = point_or_entire(rhs.linear[i]);
                b_has_lin = true;
                b_lin_max_p1 = i + 1;
            }
        }

        let mut a_quad_var_nz = [false; V];
        let mut b_quad_var_nz = [false; V];
        let mut a_quad_max_col = [0usize; V];
        let mut b_quad_max_col = [0usize; V];
        let mut a_has_quad = false;
        let mut b_has_quad = false;

        for i in 0..V {
            if !is_zero_scalar(self.quad[i][i]) {
                a_quad_var_nz[i] = true;
                a_has_quad = true;
            }

            if !is_zero_scalar(rhs.quad[i][i]) {
                b_quad_var_nz[i] = true;
                b_has_quad = true;
            }

            for j in (i + 1)..V {
                if !is_zero_scalar(self.quad[i][j]) {
                    a_quad_var_nz[i] = true;
                    a_quad_var_nz[j] = true;
                    a_quad_max_col[i] = j;
                    a_has_quad = true;
                }

                if !is_zero_scalar(rhs.quad[i][j]) {
                    b_quad_var_nz[i] = true;
                    b_quad_var_nz[j] = true;
                    b_quad_max_col[i] = j;
                    b_has_quad = true;
                }
            }
        }

        let a_q = |i: usize, j: usize| point_or_entire(self.quad[i][j]);
        let b_q = |i: usize, j: usize| point_or_entire(rhs.quad[i][j]);

        // Degree 0.
        let (c0, mut rem) = if a0_nz && b0_nz {
            split_coeff(a0 * b0)
        } else {
            (zero_scalar(), Interval::ZERO)
        };

        // Degree 1.
        let mut linear = [zero_scalar(); V];

        if (a0_nz && b_has_lin) || (b0_nz && a_has_lin) {
            for (i, slot) in linear.iter_mut().enumerate() {
                let t1 = a0_nz && b_lin_nz[i];
                let t2 = b0_nz && a_lin_nz[i];

                if !t1 && !t2 {
                    continue;
                }

                let mut sum = Interval::ZERO;

                if t1 {
                    sum += a0 * b_lin_iv[i];
                }

                if t2 {
                    sum += b0 * a_lin_iv[i];
                }

                let (mid, delta) = split_coeff(sum);
                *slot = mid;
                rem += delta * unit;
            }
        }

        // Degree 2 (upper triangle i <= j).
        let mut quad = [[zero_scalar(); V]; V];

        if (a0_nz && b_has_quad) || (b0_nz && a_has_quad) || (a_has_lin && b_has_lin) {
            for (i, quad_row) in quad.iter_mut().enumerate() {
                let d1 = a0_nz && !is_zero_scalar(rhs.quad[i][i]);
                let d2 = b0_nz && !is_zero_scalar(self.quad[i][i]);
                let d3 = a_lin_nz[i] && b_lin_nz[i];

                if d1 || d2 || d3 {
                    let mut diag_sum = Interval::ZERO;

                    if d1 {
                        diag_sum += a0 * b_q(i, i);
                    }

                    if d2 {
                        diag_sum += b0 * a_q(i, i);
                    }

                    if d3 {
                        diag_sum += a_lin_iv[i] * b_lin_iv[i];
                    }

                    let (mid, delta) = split_coeff(diag_sum);
                    quad_row[i] = mid;
                    rem += delta * sq;
                }

                let row_active = (a0_nz && b_quad_max_col[i] > i)
                    || (b0_nz && a_quad_max_col[i] > i)
                    || (a_lin_nz[i] && b_lin_max_p1 > i + 1)
                    || (b_lin_nz[i] && a_lin_max_p1 > i + 1);

                if !row_active {
                    continue;
                }

                for (j, slot) in quad_row.iter_mut().enumerate().skip(i + 1) {
                    let o1 = a0_nz && !is_zero_scalar(rhs.quad[i][j]);
                    let o2 = b0_nz && !is_zero_scalar(self.quad[i][j]);
                    let o3 = a_lin_nz[i] && b_lin_nz[j];
                    let o4 = a_lin_nz[j] && b_lin_nz[i];

                    if !(o1 || o2 || o3 || o4) {
                        continue;
                    }

                    let mut off_sum = Interval::ZERO;

                    if o1 {
                        off_sum += a0 * b_q(i, j);
                    }

                    if o2 {
                        off_sum += b0 * a_q(i, j);
                    }

                    if o3 {
                        off_sum += a_lin_iv[i] * b_lin_iv[j];
                    }

                    if o4 {
                        off_sum += a_lin_iv[j] * b_lin_iv[i];
                    }

                    let (mid, delta) = split_coeff(off_sum);
                    *slot = mid;
                    rem += delta * unit;
                }
            }
        }

        // Degree 3 cross-terms (L_A * Q_B + L_B * Q_A), grouped by distinct sorted
        // monomial triple (a <= b <= c) so cancelling terms cancel before sweeping
        // each distinct monomial independently into `rem`.
        // Bypassed completely when no linear-quadratic pair exists.
        if (a_has_lin && b_has_quad) || (b_has_lin && a_has_quad) {
            let mut deg3_vars = [0usize; V];
            let mut n3 = 0usize;
            let mut lin_vars = [0usize; V];
            let mut n_lin = 0usize;

            for k in 0..V {
                let lin_active = (b_has_quad && a_lin_nz[k]) || (a_has_quad && b_lin_nz[k]);

                if lin_active {
                    lin_vars[n_lin] = k;
                    n_lin += 1;
                }

                let quad_active =
                    (a_has_lin && b_quad_var_nz[k]) || (b_has_lin && a_quad_var_nz[k]);

                if lin_active || quad_active {
                    deg3_vars[n3] = k;
                    n3 += 1;
                }
            }

            for ia in 0..n3 {
                let a = deg3_vars[ia];
                let a_qaa_nz = !is_zero_scalar(self.quad[a][a]);
                let b_qaa_nz = !is_zero_scalar(rhs.quad[a][a]);

                if (a_lin_nz[a] && b_qaa_nz) || (b_lin_nz[a] && a_qaa_nz) {
                    let mut coeff_aaa = Interval::ZERO;

                    if a_lin_nz[a] && b_qaa_nz {
                        coeff_aaa += a_lin_iv[a] * b_q(a, a);
                    }

                    if b_lin_nz[a] && a_qaa_nz {
                        coeff_aaa += b_lin_iv[a] * a_q(a, a);
                    }

                    rem += coeff_aaa * unit;
                }

                for ib in (ia + 1)..n3 {
                    let b = deg3_vars[ib];
                    let a_qab_nz = !is_zero_scalar(self.quad[a][b]);
                    let b_qab_nz = !is_zero_scalar(rhs.quad[a][b]);
                    let a_qbb_nz = !is_zero_scalar(self.quad[b][b]);
                    let b_qbb_nz = !is_zero_scalar(rhs.quad[b][b]);

                    if (a_lin_nz[b] && b_qaa_nz)
                        || (b_lin_nz[b] && a_qaa_nz)
                        || (a_lin_nz[a] && b_qab_nz)
                        || (b_lin_nz[a] && a_qab_nz)
                    {
                        let mut coeff_aab = Interval::ZERO;

                        if a_lin_nz[b] && b_qaa_nz {
                            coeff_aab += a_lin_iv[b] * b_q(a, a);
                        }

                        if b_lin_nz[b] && a_qaa_nz {
                            coeff_aab += b_lin_iv[b] * a_q(a, a);
                        }

                        if a_lin_nz[a] && b_qab_nz {
                            coeff_aab += a_lin_iv[a] * b_q(a, b);
                        }

                        if b_lin_nz[a] && a_qab_nz {
                            coeff_aab += b_lin_iv[a] * a_q(a, b);
                        }

                        rem += coeff_aab * unit;
                    }

                    if (a_lin_nz[a] && b_qbb_nz)
                        || (b_lin_nz[a] && a_qbb_nz)
                        || (a_lin_nz[b] && b_qab_nz)
                        || (b_lin_nz[b] && a_qab_nz)
                    {
                        let mut coeff_abb = Interval::ZERO;

                        if a_lin_nz[a] && b_qbb_nz {
                            coeff_abb += a_lin_iv[a] * b_q(b, b);
                        }

                        if b_lin_nz[a] && a_qbb_nz {
                            coeff_abb += b_lin_iv[a] * a_q(b, b);
                        }

                        if a_lin_nz[b] && b_qab_nz {
                            coeff_abb += a_lin_iv[b] * b_q(a, b);
                        }

                        if b_lin_nz[b] && a_qab_nz {
                            coeff_abb += b_lin_iv[b] * a_q(a, b);
                        }

                        rem += coeff_abb * unit;
                    }

                    let has_a_bc = a_lin_nz[a] && b_quad_max_col[b] > b;
                    let has_b_bc = b_lin_nz[a] && a_quad_max_col[b] > b;
                    let has_a_ac = a_lin_nz[b] && b_quad_max_col[a] > b;
                    let has_b_ac = b_lin_nz[b] && a_quad_max_col[a] > b;
                    let has_c_ab =
                        (b_qab_nz && a_lin_max_p1 > b + 1) || (a_qab_nz && b_lin_max_p1 > b + 1);

                    if has_a_bc || has_b_bc || has_a_ac || has_b_ac {
                        for &c in &deg3_vars[(ib + 1)..n3] {
                            let t1 = has_a_bc && !is_zero_scalar(rhs.quad[b][c]);
                            let t2 = has_b_bc && !is_zero_scalar(self.quad[b][c]);
                            let t3 = has_a_ac && !is_zero_scalar(rhs.quad[a][c]);
                            let t4 = has_b_ac && !is_zero_scalar(self.quad[a][c]);
                            let t5 = b_qab_nz && a_lin_nz[c];
                            let t6 = a_qab_nz && b_lin_nz[c];

                            if !(t1 || t2 || t3 || t4 || t5 || t6) {
                                continue;
                            }

                            let mut coeff_abc = Interval::ZERO;

                            if t1 {
                                coeff_abc += a_lin_iv[a] * b_q(b, c);
                            }

                            if t2 {
                                coeff_abc += b_lin_iv[a] * a_q(b, c);
                            }

                            if t3 {
                                coeff_abc += a_lin_iv[b] * b_q(a, c);
                            }

                            if t4 {
                                coeff_abc += b_lin_iv[b] * a_q(a, c);
                            }

                            if t5 {
                                coeff_abc += a_lin_iv[c] * b_q(a, b);
                            }

                            if t6 {
                                coeff_abc += b_lin_iv[c] * a_q(a, b);
                            }

                            rem += coeff_abc * unit;
                        }
                    } else if has_c_ab {
                        for &c in &lin_vars[..n_lin] {
                            if c <= b {
                                continue;
                            }

                            let t5 = b_qab_nz && a_lin_nz[c];
                            let t6 = a_qab_nz && b_lin_nz[c];

                            if !t5 && !t6 {
                                continue;
                            }

                            let mut coeff_abc = Interval::ZERO;

                            if t5 {
                                coeff_abc += a_lin_iv[c] * b_q(a, b);
                            }

                            if t6 {
                                coeff_abc += b_lin_iv[c] * a_q(a, b);
                            }

                            rem += coeff_abc * unit;
                        }
                    }
                }
            }
        }

        // Degree 4 cross-terms (Q_A * Q_B), grouped by distinct sorted 4-tuple
        // (a <= b <= c <= d), sweeping each distinct monomial independently.
        // Even monomials t_a^4 and t_a^2 t_b^2 lie in [0, 1]; all others lie in [-1, 1].
        // Bypassed completely when either operand has a zero quadratic block.
        if a_has_quad && b_has_quad {
            let mut deg4_vars = [0usize; V];
            let mut n4 = 0usize;

            for k in 0..V {
                if a_quad_var_nz[k] || b_quad_var_nz[k] {
                    deg4_vars[n4] = k;
                    n4 += 1;
                }
            }

            for ia in 0..n4 {
                let a = deg4_vars[ia];
                let a_qaa_nz = !is_zero_scalar(self.quad[a][a]);
                let b_qaa_nz = !is_zero_scalar(rhs.quad[a][a]);

                if a_qaa_nz && b_qaa_nz {
                    rem += (a_q(a, a) * b_q(a, a)) * sq;
                }

                for ib in (ia + 1)..n4 {
                    let b = deg4_vars[ib];
                    let a_qab_nz = !is_zero_scalar(self.quad[a][b]);
                    let b_qab_nz = !is_zero_scalar(rhs.quad[a][b]);
                    let a_qbb_nz = !is_zero_scalar(self.quad[b][b]);
                    let b_qbb_nz = !is_zero_scalar(rhs.quad[b][b]);

                    if (a_qaa_nz && b_qbb_nz) || (a_qbb_nz && b_qaa_nz) || (a_qab_nz && b_qab_nz) {
                        let mut coeff_aabb = Interval::ZERO;

                        if a_qaa_nz && b_qbb_nz {
                            coeff_aabb += a_q(a, a) * b_q(b, b);
                        }

                        if a_qbb_nz && b_qaa_nz {
                            coeff_aabb += a_q(b, b) * b_q(a, a);
                        }

                        if a_qab_nz && b_qab_nz {
                            coeff_aabb += a_q(a, b) * b_q(a, b);
                        }

                        rem += coeff_aabb * sq;
                    }

                    if (a_qaa_nz && b_qab_nz) || (a_qab_nz && b_qaa_nz) {
                        let mut coeff_aaab = Interval::ZERO;

                        if a_qaa_nz && b_qab_nz {
                            coeff_aaab += a_q(a, a) * b_q(a, b);
                        }

                        if a_qab_nz && b_qaa_nz {
                            coeff_aaab += a_q(a, b) * b_q(a, a);
                        }

                        rem += coeff_aaab * unit;
                    }

                    if (a_qab_nz && b_qbb_nz) || (a_qbb_nz && b_qab_nz) {
                        let mut coeff_abbb = Interval::ZERO;

                        if a_qab_nz && b_qbb_nz {
                            coeff_abbb += a_q(a, b) * b_q(b, b);
                        }

                        if a_qbb_nz && b_qab_nz {
                            coeff_abbb += a_q(b, b) * b_q(a, b);
                        }

                        rem += coeff_abbb * unit;
                    }

                    let c_active = a_qab_nz
                        || b_qab_nz
                        || a_quad_max_col[a] > b
                        || b_quad_max_col[a] > b
                        || a_quad_max_col[b] > b
                        || b_quad_max_col[b] > b;

                    if !c_active {
                        continue;
                    }

                    for ic in (ib + 1)..n4 {
                        let c = deg4_vars[ic];
                        let a_qac_nz = !is_zero_scalar(self.quad[a][c]);
                        let b_qac_nz = !is_zero_scalar(rhs.quad[a][c]);
                        let a_qbc_nz = !is_zero_scalar(self.quad[b][c]);
                        let b_qbc_nz = !is_zero_scalar(rhs.quad[b][c]);
                        let a_qcc_nz = !is_zero_scalar(self.quad[c][c]);
                        let b_qcc_nz = !is_zero_scalar(rhs.quad[c][c]);

                        if (a_qaa_nz && b_qbc_nz)
                            || (a_qbc_nz && b_qaa_nz)
                            || (a_qab_nz && b_qac_nz)
                            || (a_qac_nz && b_qab_nz)
                        {
                            let mut coeff_aabc = Interval::ZERO;

                            if a_qaa_nz && b_qbc_nz {
                                coeff_aabc += a_q(a, a) * b_q(b, c);
                            }

                            if a_qbc_nz && b_qaa_nz {
                                coeff_aabc += a_q(b, c) * b_q(a, a);
                            }

                            if a_qab_nz && b_qac_nz {
                                coeff_aabc += a_q(a, b) * b_q(a, c);
                            }

                            if a_qac_nz && b_qab_nz {
                                coeff_aabc += a_q(a, c) * b_q(a, b);
                            }

                            rem += coeff_aabc * unit;
                        }

                        if (a_qbb_nz && b_qac_nz)
                            || (a_qac_nz && b_qbb_nz)
                            || (a_qab_nz && b_qbc_nz)
                            || (a_qbc_nz && b_qab_nz)
                        {
                            let mut coeff_abbc = Interval::ZERO;

                            if a_qbb_nz && b_qac_nz {
                                coeff_abbc += a_q(b, b) * b_q(a, c);
                            }

                            if a_qac_nz && b_qbb_nz {
                                coeff_abbc += a_q(a, c) * b_q(b, b);
                            }

                            if a_qab_nz && b_qbc_nz {
                                coeff_abbc += a_q(a, b) * b_q(b, c);
                            }

                            if a_qbc_nz && b_qab_nz {
                                coeff_abbc += a_q(b, c) * b_q(a, b);
                            }

                            rem += coeff_abbc * unit;
                        }

                        if (a_qcc_nz && b_qab_nz)
                            || (a_qab_nz && b_qcc_nz)
                            || (a_qac_nz && b_qbc_nz)
                            || (a_qbc_nz && b_qac_nz)
                        {
                            let mut coeff_abcc = Interval::ZERO;

                            if a_qcc_nz && b_qab_nz {
                                coeff_abcc += a_q(c, c) * b_q(a, b);
                            }

                            if a_qab_nz && b_qcc_nz {
                                coeff_abcc += a_q(a, b) * b_q(c, c);
                            }

                            if a_qac_nz && b_qbc_nz {
                                coeff_abcc += a_q(a, c) * b_q(b, c);
                            }

                            if a_qbc_nz && b_qac_nz {
                                coeff_abcc += a_q(b, c) * b_q(a, c);
                            }

                            rem += coeff_abcc * unit;
                        }

                        let d_ab_b = a_qab_nz && b_quad_max_col[c] > c;
                        let d_ab_a = b_qab_nz && a_quad_max_col[c] > c;
                        let d_ac_b = a_qac_nz && b_quad_max_col[b] > c;
                        let d_ac_a = b_qac_nz && a_quad_max_col[b] > c;
                        let d_bc_b = a_qbc_nz && b_quad_max_col[a] > c;
                        let d_bc_a = b_qbc_nz && a_quad_max_col[a] > c;

                        if !(d_ab_b || d_ab_a || d_ac_b || d_ac_a || d_bc_b || d_bc_a) {
                            continue;
                        }

                        let mut max_d = 0usize;

                        if d_ab_b {
                            max_d = max_d.max(b_quad_max_col[c]);
                        }

                        if d_ab_a {
                            max_d = max_d.max(a_quad_max_col[c]);
                        }

                        if d_ac_b {
                            max_d = max_d.max(b_quad_max_col[b]);
                        }

                        if d_ac_a {
                            max_d = max_d.max(a_quad_max_col[b]);
                        }

                        if d_bc_b {
                            max_d = max_d.max(b_quad_max_col[a]);
                        }

                        if d_bc_a {
                            max_d = max_d.max(a_quad_max_col[a]);
                        }

                        for &d in &deg4_vars[(ic + 1)..n4] {
                            if d > max_d {
                                break;
                            }

                            let t1 = d_ab_b && !is_zero_scalar(rhs.quad[c][d]);
                            let t2 = d_ab_a && !is_zero_scalar(self.quad[c][d]);
                            let t3 = d_ac_b && !is_zero_scalar(rhs.quad[b][d]);
                            let t4 = d_ac_a && !is_zero_scalar(self.quad[b][d]);
                            let t5 = d_bc_b && !is_zero_scalar(rhs.quad[a][d]);
                            let t6 = d_bc_a && !is_zero_scalar(self.quad[a][d]);

                            if !(t1 || t2 || t3 || t4 || t5 || t6) {
                                continue;
                            }

                            let mut coeff_abcd = Interval::ZERO;

                            if t1 {
                                coeff_abcd += a_q(a, b) * b_q(c, d);
                            }

                            if t2 {
                                coeff_abcd += a_q(c, d) * b_q(a, b);
                            }

                            if t3 {
                                coeff_abcd += a_q(a, c) * b_q(b, d);
                            }

                            if t4 {
                                coeff_abcd += a_q(b, d) * b_q(a, c);
                            }

                            if t5 {
                                coeff_abcd += a_q(a, d) * b_q(b, c);
                            }

                            if t6 {
                                coeff_abcd += a_q(b, c) * b_q(a, d);
                            }

                            rem += coeff_abcd * unit;
                        }
                    }
                }
            }
        }

        // Remainder cross-terms: P_A * I_B + P_B * I_A + I_A * I_B.
        if rhs.remainder != Interval::ZERO {
            rem += self.poly_enclosure() * rhs.remainder;
        }

        if self.remainder != Interval::ZERO {
            rem += rhs.poly_enclosure() * self.remainder;
            rem += self.remainder * rhs.remainder;
        }

        Self {
            c0,
            linear,
            quad,
            remainder: rem,
        }
    }

    pub(super) fn square(self) -> Self {
        if self.remainder.is_empty() {
            return Self::empty();
        }

        let unit = unit_interval::<F>();
        let sq = unit_square_interval::<F>();
        let two = int_interval::<F>(2);

        let a0_nz = !is_zero_scalar(self.c0);
        let a0 = if a0_nz {
            point_or_entire(self.c0)
        } else {
            Interval::ZERO
        };
        let two_a0 = two * a0;

        let mut lin_nz = [false; V];
        let mut lin_iv = [Interval::<F>::ZERO; V];
        let mut lin_vars = [0usize; V];
        let mut n_lin = 0usize;
        let mut lin_max_p1 = 0usize;

        for i in 0..V {
            if !is_zero_scalar(self.linear[i]) {
                lin_nz[i] = true;
                lin_iv[i] = point_or_entire(self.linear[i]);
                lin_vars[n_lin] = i;
                n_lin += 1;
                lin_max_p1 = i + 1;
            }
        }

        let has_lin = n_lin > 0;
        let mut quad_var_nz = [false; V];
        let mut quad_max_col = [0usize; V];
        let mut has_quad = false;
        let mut quad_direct_enc = Interval::ZERO;

        for i in 0..V {
            if !is_zero_scalar(self.quad[i][i]) {
                quad_var_nz[i] = true;
                has_quad = true;
                quad_direct_enc += point_or_entire(self.quad[i][i]) * sq;
            }

            for j in (i + 1)..V {
                if !is_zero_scalar(self.quad[i][j]) {
                    quad_var_nz[i] = true;
                    quad_var_nz[j] = true;
                    quad_max_col[i] = j;
                    has_quad = true;
                    quad_direct_enc += point_or_entire(self.quad[i][j]) * unit;
                }
            }
        }

        let q = |i: usize, j: usize| point_or_entire(self.quad[i][j]);

        // Degree 0: a0^2 >= 0.
        let (c0, mut rem) = if a0_nz {
            split_coeff(a0.square())
        } else {
            (zero_scalar(), Interval::ZERO)
        };

        // Degree 1: 2 * a0 * L.
        let mut linear = [zero_scalar(); V];

        if a0_nz && has_lin {
            for &i in &lin_vars[..n_lin] {
                let (mid, delta) = split_coeff(two_a0 * lin_iv[i]);
                linear[i] = mid;
                rem += delta * unit;
            }
        }

        // Degree 2: 2 * a0 * Q + L^2.
        let mut quad = [[zero_scalar(); V]; V];

        if (a0_nz && has_quad) || has_lin {
            for (i, quad_row) in quad.iter_mut().enumerate() {
                let d1 = a0_nz && !is_zero_scalar(self.quad[i][i]);
                let d2 = lin_nz[i];

                if d1 || d2 {
                    let mut diag_sum = Interval::ZERO;

                    if d1 {
                        diag_sum += two_a0 * q(i, i);
                    }

                    if d2 {
                        diag_sum += lin_iv[i].square();
                    }

                    let (mid, delta) = split_coeff(diag_sum);
                    quad_row[i] = mid;
                    rem += delta * sq;
                }

                let row_active =
                    (a0_nz && quad_max_col[i] > i) || (lin_nz[i] && lin_max_p1 > i + 1);

                if !row_active {
                    continue;
                }

                for (j, slot) in quad_row.iter_mut().enumerate().skip(i + 1) {
                    let o1 = a0_nz && !is_zero_scalar(self.quad[i][j]);
                    let o2 = lin_nz[i] && lin_nz[j];

                    if !o1 && !o2 {
                        continue;
                    }

                    let mut off_sum = Interval::ZERO;

                    if o1 {
                        off_sum += two_a0 * q(i, j);
                    }

                    if o2 {
                        off_sum += two * (lin_iv[i] * lin_iv[j]);
                    }

                    let (mid, delta) = split_coeff(off_sum);
                    *slot = mid;
                    rem += delta * unit;
                }
            }
        }

        // Degree 3: 2 * L * Q, exploiting symmetry (half the cross terms of `mul`).
        if has_lin && has_quad {
            let mut deg3_vars = [0usize; V];
            let mut n3 = 0usize;

            for k in 0..V {
                if lin_nz[k] || quad_var_nz[k] {
                    deg3_vars[n3] = k;
                    n3 += 1;
                }
            }

            let mut deg3_rem = Interval::ZERO;

            for ia in 0..n3 {
                let a = deg3_vars[ia];
                let qaa_nz = !is_zero_scalar(self.quad[a][a]);

                if lin_nz[a] && qaa_nz {
                    deg3_rem += (lin_iv[a] * q(a, a)) * unit;
                }

                for ib in (ia + 1)..n3 {
                    let b = deg3_vars[ib];
                    let qab_nz = !is_zero_scalar(self.quad[a][b]);
                    let qbb_nz = !is_zero_scalar(self.quad[b][b]);

                    if (lin_nz[b] && qaa_nz) || (lin_nz[a] && qab_nz) {
                        let mut coeff_aab = Interval::ZERO;

                        if lin_nz[b] && qaa_nz {
                            coeff_aab += lin_iv[b] * q(a, a);
                        }

                        if lin_nz[a] && qab_nz {
                            coeff_aab += lin_iv[a] * q(a, b);
                        }

                        deg3_rem += coeff_aab * unit;
                    }

                    if (lin_nz[a] && qbb_nz) || (lin_nz[b] && qab_nz) {
                        let mut coeff_abb = Interval::ZERO;

                        if lin_nz[a] && qbb_nz {
                            coeff_abb += lin_iv[a] * q(b, b);
                        }

                        if lin_nz[b] && qab_nz {
                            coeff_abb += lin_iv[b] * q(a, b);
                        }

                        deg3_rem += coeff_abb * unit;
                    }

                    let has_a_bc = lin_nz[a] && quad_max_col[b] > b;
                    let has_b_ac = lin_nz[b] && quad_max_col[a] > b;
                    let has_c_ab = qab_nz && lin_max_p1 > b + 1;

                    if has_a_bc || has_b_ac {
                        for &c in &deg3_vars[(ib + 1)..n3] {
                            let t1 = has_a_bc && !is_zero_scalar(self.quad[b][c]);
                            let t2 = has_b_ac && !is_zero_scalar(self.quad[a][c]);
                            let t3 = qab_nz && lin_nz[c];

                            if !(t1 || t2 || t3) {
                                continue;
                            }

                            let mut coeff_abc = Interval::ZERO;

                            if t1 {
                                coeff_abc += lin_iv[a] * q(b, c);
                            }

                            if t2 {
                                coeff_abc += lin_iv[b] * q(a, c);
                            }

                            if t3 {
                                coeff_abc += lin_iv[c] * q(a, b);
                            }

                            deg3_rem += coeff_abc * unit;
                        }
                    } else if has_c_ab {
                        for &c in &lin_vars[..n_lin] {
                            if c > b {
                                deg3_rem += (lin_iv[c] * q(a, b)) * unit;
                            }
                        }
                    }
                }
            }

            rem += two * deg3_rem;
        }

        // Degree 4: Q(t)^2 >= 0 for all t in [-1, 1]^V.
        // Exploits symmetry (half the cross terms, diagonal squares >= 0) and
        // intersects with Q([-1, 1]^V)^2 subset [0, +inf).
        if has_quad {
            let mut deg4_vars = [0usize; V];
            let mut n4 = 0usize;

            for (k, &nz) in quad_var_nz.iter().enumerate() {
                if nz {
                    deg4_vars[n4] = k;
                    n4 += 1;
                }
            }

            let mut deg4_rem = Interval::ZERO;

            for ia in 0..n4 {
                let a = deg4_vars[ia];
                let qaa_nz = !is_zero_scalar(self.quad[a][a]);

                if qaa_nz {
                    deg4_rem += q(a, a).square() * sq;
                }

                for ib in (ia + 1)..n4 {
                    let b = deg4_vars[ib];
                    let qab_nz = !is_zero_scalar(self.quad[a][b]);
                    let qbb_nz = !is_zero_scalar(self.quad[b][b]);

                    if (qaa_nz && qbb_nz) || qab_nz {
                        let mut coeff_aabb = Interval::ZERO;

                        if qaa_nz && qbb_nz {
                            coeff_aabb += two * (q(a, a) * q(b, b));
                        }

                        if qab_nz {
                            coeff_aabb += q(a, b).square();
                        }

                        deg4_rem += coeff_aabb * sq;
                    }

                    if qaa_nz && qab_nz {
                        deg4_rem += (two * (q(a, a) * q(a, b))) * unit;
                    }

                    if qab_nz && qbb_nz {
                        deg4_rem += (two * (q(a, b) * q(b, b))) * unit;
                    }

                    let c_active = qab_nz || quad_max_col[a] > b || quad_max_col[b] > b;

                    if !c_active {
                        continue;
                    }

                    for ic in (ib + 1)..n4 {
                        let c = deg4_vars[ic];
                        let qac_nz = !is_zero_scalar(self.quad[a][c]);
                        let qbc_nz = !is_zero_scalar(self.quad[b][c]);
                        let qcc_nz = !is_zero_scalar(self.quad[c][c]);

                        if (qaa_nz && qbc_nz) || (qab_nz && qac_nz) {
                            let mut half_aabc = Interval::ZERO;

                            if qaa_nz && qbc_nz {
                                half_aabc += q(a, a) * q(b, c);
                            }

                            if qab_nz && qac_nz {
                                half_aabc += q(a, b) * q(a, c);
                            }

                            deg4_rem += (two * half_aabc) * unit;
                        }

                        if (qbb_nz && qac_nz) || (qab_nz && qbc_nz) {
                            let mut half_abbc = Interval::ZERO;

                            if qbb_nz && qac_nz {
                                half_abbc += q(b, b) * q(a, c);
                            }

                            if qab_nz && qbc_nz {
                                half_abbc += q(a, b) * q(b, c);
                            }

                            deg4_rem += (two * half_abbc) * unit;
                        }

                        if (qcc_nz && qab_nz) || (qac_nz && qbc_nz) {
                            let mut half_abcc = Interval::ZERO;

                            if qcc_nz && qab_nz {
                                half_abcc += q(c, c) * q(a, b);
                            }

                            if qac_nz && qbc_nz {
                                half_abcc += q(a, c) * q(b, c);
                            }

                            deg4_rem += (two * half_abcc) * unit;
                        }

                        let d_ab = qab_nz && quad_max_col[c] > c;
                        let d_ac = qac_nz && quad_max_col[b] > c;
                        let d_bc = qbc_nz && quad_max_col[a] > c;

                        if !(d_ab || d_ac || d_bc) {
                            continue;
                        }

                        let mut max_d = 0usize;

                        if d_ab {
                            max_d = max_d.max(quad_max_col[c]);
                        }

                        if d_ac {
                            max_d = max_d.max(quad_max_col[b]);
                        }

                        if d_bc {
                            max_d = max_d.max(quad_max_col[a]);
                        }

                        for &d in &deg4_vars[(ic + 1)..n4] {
                            if d > max_d {
                                break;
                            }

                            let t1 = d_ab && !is_zero_scalar(self.quad[c][d]);
                            let t2 = d_ac && !is_zero_scalar(self.quad[b][d]);
                            let t3 = d_bc && !is_zero_scalar(self.quad[a][d]);

                            if !(t1 || t2 || t3) {
                                continue;
                            }

                            let mut half_abcd = Interval::ZERO;

                            if t1 {
                                half_abcd += q(a, b) * q(c, d);
                            }

                            if t2 {
                                half_abcd += q(a, c) * q(b, d);
                            }

                            if t3 {
                                half_abcd += q(a, d) * q(b, c);
                            }

                            deg4_rem += (two * half_abcd) * unit;
                        }
                    }
                }
            }

            // Because Q(t)^2 >= 0 and Q(t) in quad_direct_enc for all t in [-1, 1]^V,
            // intersecting with quad_direct_enc.square() enforces both Q(t)^2 >= 0
            // and the quadratic range bound without breaking soundness.
            rem += deg4_rem.intersection(quad_direct_enc.square());
        }

        // Remainder cross-terms: 2 * P(t) * I + I^2 (with I^2 >= 0 via Interval::square).
        if self.remainder != Interval::ZERO {
            rem += two * self.poly_enclosure() * self.remainder + self.remainder.square();
        }

        Self {
            c0,
            linear,
            quad,
            remainder: rem,
        }
    }

    pub(super) fn powi(self, mut exp: u32) -> Self {
        if self.remainder.is_empty() {
            return Self::empty();
        }

        let mut acc = Self::from_interval(Interval::ONE);
        let mut base = self;

        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul(base);
            }

            exp >>= 1;

            if exp > 0 {
                base = base.square();
            }
        }

        acc
    }
}
