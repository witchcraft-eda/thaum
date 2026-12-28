use broomstick_interval::conversion::Endpoint;

use super::helpers::{
    domain_center_and_radius, int_interval, is_point_interval, is_zero_scalar, point_or_entire,
    scalar_eq, split_coeff, unit_interval, zero_scalar,
};
use crate::{EnclosureError, EnclosureScalar, Interval};

/// Exact 1D enclosure of $l_i t_i + q_{ii} t_i^2$ over an arbitrary interval $t_i$,
/// combining endpoint + interior stationary point evaluation with direct interval
/// arithmetic.
fn eval_diag_quadratic<F: EnclosureScalar>(
    li: Interval<F>,
    qii: Interval<F>,
    ti: Interval<F>,
) -> Interval<F> {
    if qii == Interval::ZERO {
        return li * ti;
    }

    if li == Interval::ZERO {
        return qii * ti.square();
    }

    let direct = li * ti + qii * ti.square();

    let Some((lo, hi)) = ti.bounds() else {
        return Interval::empty();
    };

    let (Ok(lo_iv), Ok(hi_iv)) = (Interval::point(lo), Interval::point(hi)) else {
        return direct;
    };

    let g_lo = lo_iv * (li + qii * lo_iv);
    let g_hi = hi_iv * (li + qii * hi_iv);
    let mut exact = g_lo.hull(g_hi);

    if !qii.contains_zero() {
        let two_q = int_interval::<F>(2) * qii;

        if let Ok(t_star) = (-li).checked_div(two_q) {
            if t_star.overlaps(ti) {
                let four_q = int_interval::<F>(4) * qii;

                if let Ok(vertex) = (-(li.square())).checked_div(four_q) {
                    exact = exact.hull(vertex);
                } else {
                    return direct;
                }
            }
        } else {
            return direct;
        }
    }

    exact.intersection(direct)
}

#[derive(Clone, Copy)]
pub(super) struct MultiCore<F: EnclosureScalar, const V: usize> {
    pub(super) c0: F,
    pub(super) linear: [F; V],
    pub(super) quad: [[F; V]; V],
    pub(super) remainder: Interval<F>,
}

impl<F: EnclosureScalar, const V: usize> PartialEq for MultiCore<F, V> {
    fn eq(&self, other: &Self) -> bool {
        scalar_eq(self.c0, other.c0)
            && self.remainder == other.remainder
            && self
                .linear
                .iter()
                .zip(other.linear.iter())
                .all(|(&a, &b)| scalar_eq(a, b))
            && self
                .quad
                .iter()
                .zip(other.quad.iter())
                .all(|(r1, r2)| r1.iter().zip(r2.iter()).all(|(&a, &b)| scalar_eq(a, b)))
    }
}

impl<F: EnclosureScalar, const V: usize> MultiCore<F, V> {
    pub(super) fn empty() -> Self {
        Self {
            c0: zero_scalar(),
            linear: [zero_scalar(); V],
            quad: [[zero_scalar(); V]; V],
            remainder: Interval::empty(),
        }
    }

    pub(super) fn from_interval(value: Interval<F>) -> Self {
        let (mid, delta) = split_coeff(value);

        Self {
            c0: mid,
            linear: [zero_scalar(); V],
            quad: [[zero_scalar(); V]; V],
            remainder: delta,
        }
    }

    pub(super) fn constant(value: F) -> Result<Self, EnclosureError> {
        let pt = Interval::point(value)?;

        Ok(Self::from_interval(pt))
    }

    pub(super) fn variable(index: usize, domain: Interval<F>) -> Result<Self, EnclosureError> {
        if index >= V {
            return Err(EnclosureError::OutsideDomain);
        }

        let (mid_iv, _, radius) = domain_center_and_radius(domain)?;
        let mid = mid_iv.lower().ok_or(EnclosureError::OutsideDomain)?;

        let mut linear = [zero_scalar(); V];
        linear[index] = radius;

        Ok(Self {
            c0: mid,
            linear,
            quad: [[zero_scalar(); V]; V],
            remainder: Interval::ZERO,
        })
    }

    pub(super) fn poly_enclosure(&self) -> Interval<F> {
        let unit = unit_interval::<F>();

        self.eval_poly_on_box(&[unit; V])
    }

    #[inline]
    pub(super) fn enclosure(&self) -> Interval<F> {
        self.poly_enclosure() + self.remainder
    }

    /// Fold a sorted list of pinned (point-interval) axes into `(c0_iv, lin_iv)`,
    /// eliminating all cross-terms involving those axes.
    fn fold_pinned_axes(
        &self,
        pinned: &[usize],
        rem_active: &[usize],
        pin_val: &[Interval<F>; V],
        mut c0_iv: Interval<F>,
        mut lin_iv: [Interval<F>; V],
    ) -> (Interval<F>, [Interval<F>; V]) {
        for (ip, &p) in pinned.iter().enumerate() {
            let tp = pin_val[p];
            let mut inner = lin_iv[p];

            if !is_zero_scalar(self.quad[p][p]) {
                inner += point_or_entire(self.quad[p][p]) * tp;
            }

            for &p2 in &pinned[(ip + 1)..] {
                if !is_zero_scalar(self.quad[p][p2]) {
                    inner += point_or_entire(self.quad[p][p2]) * pin_val[p2];
                }
            }

            if inner != Interval::ZERO {
                c0_iv += tp * inner;
            }

            for &r in rem_active {
                let (lo_idx, hi_idx) = if p < r { (p, r) } else { (r, p) };

                if !is_zero_scalar(self.quad[lo_idx][hi_idx]) {
                    lin_iv[r] += point_or_entire(self.quad[lo_idx][hi_idx]) * tp;
                }
            }
        }

        (c0_iv, lin_iv)
    }

    /// Compute rigorous directed-rounding interval enclosures of
    /// `dp/dt_i = lin_iv[i] + 2 * q_ii * t_i + sum_{j != i, j in active} q_ij * t_j`
    /// for all `i` in `active`.
    fn partial_derivative_bounds(
        &self,
        active: &[usize],
        lin_iv: &[Interval<F>; V],
        t: &[Interval<F>; V],
    ) -> [Interval<F>; V] {
        let two = int_interval::<F>(2);
        let mut dp = [Interval::<F>::ZERO; V];

        for &i in active {
            let mut acc = lin_iv[i];

            if !is_zero_scalar(self.quad[i][i]) {
                acc += (two * point_or_entire(self.quad[i][i])) * t[i];
            }

            dp[i] = acc;
        }

        for (ia, &i) in active.iter().enumerate() {
            for &j in &active[(ia + 1)..] {
                if !is_zero_scalar(self.quad[i][j]) {
                    let qij = point_or_entire(self.quad[i][j]);
                    dp[i] += qij * t[j];
                    dp[j] += qij * t[i];
                }
            }
        }

        dp
    }

    /// Enclose the reduced quadratic over `active` using exact 1D diagonal bounds
    /// intersected with bilinear factorization (without monotonicity reduction).
    fn eval_active_poly_basic(
        &self,
        active: &[usize],
        c0_iv: Interval<F>,
        lin_iv: &[Interval<F>; V],
        t: &[Interval<F>; V],
    ) -> Interval<F> {
        if active.is_empty() {
            return c0_iv;
        }

        // Form 1: exact 1D diagonal quadratic bounds + direct off-diagonal products.
        let mut diag_form = c0_iv;

        for (ia, &i) in active.iter().enumerate() {
            let ti = t[i];
            let li = lin_iv[i];
            let qii = if is_zero_scalar(self.quad[i][i]) {
                Interval::ZERO
            } else {
                point_or_entire(self.quad[i][i])
            };

            if li != Interval::ZERO || qii != Interval::ZERO {
                diag_form += eval_diag_quadratic(li, qii, ti);
            }

            for &j in &active[(ia + 1)..] {
                if !is_zero_scalar(self.quad[i][j]) {
                    diag_form += point_or_entire(self.quad[i][j]) * ti * t[j];
                }
            }
        }

        // Form 2: bilinearly factored evaluation c0 + sum_i t_i * (l_i + q_ii * t_i + sum_{j>i} q_ij * t_j).
        let mut factored = c0_iv;

        for (ia, &i) in active.iter().enumerate() {
            let ti = t[i];
            let mut inner = lin_iv[i];

            if !is_zero_scalar(self.quad[i][i]) {
                inner += point_or_entire(self.quad[i][i]) * ti;
            }

            for &j in &active[(ia + 1)..] {
                if !is_zero_scalar(self.quad[i][j]) {
                    inner += point_or_entire(self.quad[i][j]) * t[j];
                }
            }

            if inner != Interval::ZERO {
                factored += ti * inner;
            }
        }

        diag_form.intersection(factored)
    }

    /// Enclose the reduced quadratic over `active`, applying up to `mono_depth`
    /// passes of certified `O(V^2)` partial-derivative monotonicity reduction
    /// intersected with the basic enclosure forms.
    fn eval_active_poly(
        &self,
        active: &[usize],
        c0_iv: Interval<F>,
        lin_iv: &[Interval<F>; V],
        t: &[Interval<F>; V],
        mono_depth: u8,
    ) -> Interval<F> {
        let base = self.eval_active_poly_basic(active, c0_iv, lin_iv, t);

        if mono_depth == 0 || active.is_empty() {
            return base;
        }

        let dp = self.partial_derivative_bounds(active, lin_iv, t);

        let mut pinned = [0usize; V];
        let mut p_len = 0usize;
        let mut rem_active = [0usize; V];
        let mut r_len = 0usize;
        let mut min_pin = [Interval::<F>::ZERO; V];
        let mut max_pin = [Interval::<F>::ZERO; V];

        for &i in active {
            if let Some((dp_lo, dp_hi)) = dp[i].endpoints()
                && let Some((lo, hi)) = t[i].bounds()
                && let (Ok(lo_pt), Ok(hi_pt)) = (Interval::point(lo), Interval::point(hi))
            {
                if dp_lo >= Endpoint::ZERO {
                    pinned[p_len] = i;
                    p_len += 1;
                    min_pin[i] = lo_pt;
                    max_pin[i] = hi_pt;
                    continue;
                }

                if dp_hi <= Endpoint::ZERO {
                    pinned[p_len] = i;
                    p_len += 1;
                    min_pin[i] = hi_pt;
                    max_pin[i] = lo_pt;
                    continue;
                }
            }

            rem_active[r_len] = i;
            r_len += 1;
        }

        if p_len == 0 {
            return base;
        }

        let (min_c0, min_lin) = self.fold_pinned_axes(
            &pinned[..p_len],
            &rem_active[..r_len],
            &min_pin,
            c0_iv,
            *lin_iv,
        );
        let min_enc =
            self.eval_active_poly(&rem_active[..r_len], min_c0, &min_lin, t, mono_depth - 1);

        let (max_c0, max_lin) = self.fold_pinned_axes(
            &pinned[..p_len],
            &rem_active[..r_len],
            &max_pin,
            c0_iv,
            *lin_iv,
        );
        let max_enc =
            self.eval_active_poly(&rem_active[..r_len], max_c0, &max_lin, t, mono_depth - 1);

        if let (Some((lo_ep, _)), Some((_, hi_ep))) = (min_enc.endpoints(), max_enc.endpoints())
            && let Ok(mono_enc) = Interval::from_endpoints(Some((lo_ep, hi_ep)))
        {
            base.intersection(mono_enc)
        } else {
            base
        }
    }

    fn eval_poly_on_box(&self, t: &[Interval<F>; V]) -> Interval<F> {
        if t.iter().any(|ti| ti.is_empty()) {
            return Interval::empty();
        }

        let c0_iv = if is_zero_scalar(self.c0) {
            Interval::ZERO
        } else {
            point_or_entire(self.c0)
        };

        let mut lin_iv = [Interval::<F>::ZERO; V];
        let mut point_axes = [0usize; V];
        let mut p_len = 0usize;
        let mut wide_axes = [0usize; V];
        let mut w_len = 0usize;

        for (i, &ti) in t.iter().enumerate() {
            if !is_zero_scalar(self.linear[i]) {
                lin_iv[i] = point_or_entire(self.linear[i]);
            }

            if is_point_interval(ti) {
                point_axes[p_len] = i;
                p_len += 1;
            } else {
                wide_axes[w_len] = i;
                w_len += 1;
            }
        }

        // Fast single-pass factored evaluation when every axis is a point interval.
        if w_len == 0 {
            let (folded_c0, _) = self.fold_pinned_axes(&point_axes[..p_len], &[], t, c0_iv, lin_iv);
            return folded_c0;
        }

        let (eff_c0, eff_lin) = if p_len > 0 {
            self.fold_pinned_axes(&point_axes[..p_len], &wide_axes[..w_len], t, c0_iv, lin_iv)
        } else {
            (c0_iv, lin_iv)
        };

        self.eval_active_poly(&wide_axes[..w_len], eff_c0, &eff_lin, t, 2)
    }

    pub(super) fn eval_normalized(&self, t: &[Interval<F>; V]) -> Interval<F> {
        if self.remainder.is_empty() || t.iter().any(|ti| ti.is_empty()) {
            return Interval::empty();
        }

        self.eval_poly_on_box(t) + self.remainder
    }

    pub(super) fn enclosure_subdivided(&self, subdivisions_per_axis: usize) -> Interval<F> {
        const MAX_CELLS: usize = 4096;
        const MAX_PRECOMP_K: usize = 64;

        let base = self.enclosure();

        if subdivisions_per_axis <= 1 || V == 0 || self.remainder.is_empty() {
            return base;
        }

        let unit = unit_interval::<F>();
        let unit_box = [unit; V];
        let c0_iv = if is_zero_scalar(self.c0) {
            Interval::ZERO
        } else {
            point_or_entire(self.c0)
        };

        let mut lin_iv = [Interval::<F>::ZERO; V];
        let mut all_axes = [0usize; V];

        for i in 0..V {
            all_axes[i] = i;

            if !is_zero_scalar(self.linear[i]) {
                lin_iv[i] = point_or_entire(self.linear[i]);
            }
        }

        // Pin certified monotone axes to their exact endpoints and only subdivide
        // non-monotone axes.
        let dp = self.partial_derivative_bounds(&all_axes, &lin_iv, &unit_box);
        let neg_one = -Interval::ONE;
        let pos_one = Interval::ONE;

        let mut mono_axes = [0usize; V];
        let mut m_len = 0usize;
        let mut non_mono_axes = [0usize; V];
        let mut nm_len = 0usize;
        let mut min_pin = [Interval::<F>::ZERO; V];
        let mut max_pin = [Interval::<F>::ZERO; V];

        for i in 0..V {
            if let Some((dp_lo, dp_hi)) = dp[i].endpoints() {
                if dp_lo >= Endpoint::ZERO {
                    mono_axes[m_len] = i;
                    m_len += 1;
                    min_pin[i] = neg_one;
                    max_pin[i] = pos_one;
                    continue;
                }

                if dp_hi <= Endpoint::ZERO {
                    mono_axes[m_len] = i;
                    m_len += 1;
                    min_pin[i] = pos_one;
                    max_pin[i] = neg_one;
                    continue;
                }
            }

            non_mono_axes[nm_len] = i;
            nm_len += 1;
        }

        if nm_len == 0 {
            return base;
        }

        let Ok(nm_u32) = u32::try_from(nm_len) else {
            return base;
        };

        let Some(total_cells) = subdivisions_per_axis.checked_pow(nm_u32) else {
            return base;
        };

        if total_cells > MAX_CELLS {
            return base;
        }

        let (min_c0, min_lin, max_c0, max_lin) = if m_len > 0 {
            let (mc0, mlin) = self.fold_pinned_axes(
                &mono_axes[..m_len],
                &non_mono_axes[..nm_len],
                &min_pin,
                c0_iv,
                lin_iv,
            );
            let (xc0, xlin) = self.fold_pinned_axes(
                &mono_axes[..m_len],
                &non_mono_axes[..nm_len],
                &max_pin,
                c0_iv,
                lin_iv,
            );
            (mc0, mlin, xc0, xlin)
        } else {
            (c0_iv, lin_iv, c0_iv, lin_iv)
        };

        let k = subdivisions_per_axis;
        let k_iv = int_interval::<F>(k);
        let two = int_interval::<F>(2);
        let mut t_box = unit_box;
        let mut min_hull = Interval::empty();
        let mut max_hull = Interval::empty();

        if nm_len == 1 {
            let axis = non_mono_axes[0];
            let mut prev_edge = neg_one;

            for idx in 0..k {
                let next_edge = if idx + 1 == k {
                    pos_one
                } else {
                    (two * int_interval::<F>(idx + 1))
                        .checked_div(k_iv)
                        .unwrap_or_else(|_| Interval::entire())
                        - pos_one
                };

                t_box[axis] = prev_edge.hull(next_edge).intersection(unit);
                prev_edge = next_edge;

                if m_len == 0 {
                    min_hull = min_hull.hull(self.eval_active_poly(
                        &non_mono_axes[..1],
                        min_c0,
                        &min_lin,
                        &t_box,
                        1,
                    ));
                } else {
                    min_hull = min_hull.hull(self.eval_active_poly(
                        &non_mono_axes[..1],
                        min_c0,
                        &min_lin,
                        &t_box,
                        1,
                    ));
                    max_hull = max_hull.hull(self.eval_active_poly(
                        &non_mono_axes[..1],
                        max_c0,
                        &max_lin,
                        &t_box,
                        1,
                    ));
                }
            }
        } else {
            // Since k^nm_len <= 4096 and nm_len >= 2, k <= 64 always holds.
            debug_assert!(k <= MAX_PRECOMP_K);

            let mut sub_ivs = [unit; MAX_PRECOMP_K];
            let mut prev_edge = neg_one;

            for (idx, slot) in sub_ivs.iter_mut().take(k).enumerate() {
                let next_edge = if idx + 1 == k {
                    pos_one
                } else {
                    (two * int_interval::<F>(idx + 1))
                        .checked_div(k_iv)
                        .unwrap_or_else(|_| Interval::entire())
                        - pos_one
                };

                *slot = prev_edge.hull(next_edge).intersection(unit);
                prev_edge = next_edge;
            }

            let mut digits = [0usize; V];

            for &axis in &non_mono_axes[..nm_len] {
                t_box[axis] = sub_ivs[0];
            }

            for _ in 0..total_cells {
                if m_len == 0 {
                    min_hull = min_hull.hull(self.eval_active_poly(
                        &non_mono_axes[..nm_len],
                        min_c0,
                        &min_lin,
                        &t_box,
                        1,
                    ));
                } else {
                    min_hull = min_hull.hull(self.eval_active_poly(
                        &non_mono_axes[..nm_len],
                        min_c0,
                        &min_lin,
                        &t_box,
                        1,
                    ));
                    max_hull = max_hull.hull(self.eval_active_poly(
                        &non_mono_axes[..nm_len],
                        max_c0,
                        &max_lin,
                        &t_box,
                        1,
                    ));
                }

                for d in 0..nm_len {
                    digits[d] += 1;

                    if digits[d] < k {
                        t_box[non_mono_axes[d]] = sub_ivs[digits[d]];
                        break;
                    }

                    digits[d] = 0;
                    t_box[non_mono_axes[d]] = sub_ivs[0];
                }
            }
        }

        let poly_hull = if m_len == 0 {
            min_hull
        } else if let (Some((lo_ep, _)), Some((_, hi_ep))) =
            (min_hull.endpoints(), max_hull.endpoints())
            && let Ok(combined) = Interval::from_endpoints(Some((lo_ep, hi_ep)))
        {
            combined
        } else {
            min_hull.hull(max_hull)
        };

        (poly_hull + self.remainder).intersection(base)
    }
}
