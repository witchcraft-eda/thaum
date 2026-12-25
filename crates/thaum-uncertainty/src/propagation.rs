//! Weighted sensitivity projections and variance attribution.
use super::*;

impl UncertaintyModel {
    fn projection_scale(&self, sens: &[(SourceId, f64)]) -> Option<f64> {
        let mut largest = 0.0_f64;
        for &(id, coeff) in sens {
            let term = coeff * self.source(id)?.std_uncertainty_si;
            if !term.is_finite() {
                return None;
            }
            largest = largest.max(term.abs());
        }
        // Lift uniformly tiny inputs so weak correlations survive projection.
        // Otherwise only reserve enough headroom to sum the active sources.
        // Scaling all the way down by the largest term can erase unrelated
        // contributions, even when that term subsequently cancels.
        let headroom = 2.0 * binary_scale(sens.len().max(1) as f64);
        Some(if largest > f64::MAX / headroom {
            headroom
        } else {
            binary_scale(largest).min(1.0)
        })
    }

    /// The orthogonal components of Fᵀ Jᵀ, keyed by source block and
    /// factor column. Each group occupies at most its number of source IDs.
    /// Project first so cancellation occurs before choosing a norm scale.
    fn projections<'a>(
        &'a self,
        sens: &'a [(SourceId, f64)],
        scale: f64,
    ) -> impl Iterator<Item = (usize, f64)> + 'a {
        sens.chunk_by(|a, b| a.0.registration == b.0.registration)
            .flat_map(move |block| {
                let (id, coeff) = block[0];
                let rec = &self.sources[id.index];
                let group = match rec.block {
                    SourceBlockRef::Independent => None,
                    SourceBlockRef::Group { group_index, .. } => Some(&self.groups[group_index]),
                };
                (0..group.map_or(1, |g| g.cov.rank())).map(move |k| match group {
                    None => (
                        id.index,
                        scaled_product(coeff, rec.std_uncertainty_si, scale),
                    ),
                    Some(g) => (
                        g.start_source + k,
                        g.cov.project(k, g.start_source, block, scale),
                    ),
                })
            })
    }

    fn projected_norm(&self, sens: &[(SourceId, f64)], scale: f64) -> f64 {
        self.projections(sens, scale)
            .fold(0.0, |norm, (_, v)| norm.hypot(v))
    }

    pub(super) fn eval_std_si(&self, sens: &[(SourceId, f64)]) -> f64 {
        self.projection_scale(sens)
            .map_or(f64::NAN, |scale| self.projected_norm(sens, scale) * scale)
    }

    /// Merge the sparse projections without scaling shared components by
    /// the size of unrelated sources in either operand.
    fn shared_projections<'a>(
        &'a self,
        sens_a: &'a [(SourceId, f64)],
        sens_b: &'a [(SourceId, f64)],
        scale_a: f64,
        scale_b: f64,
    ) -> impl Iterator<Item = [f64; 2]> + 'a {
        let mut b = self.projections(sens_b, scale_b).peekable();
        self.projections(sens_a, scale_a)
            .filter_map(move |(ia, va)| {
                while b.peek().is_some_and(|&(ib, _)| ib < ia) {
                    b.next();
                }
                if b.peek()?.0 == ia {
                    Some([va, b.next()?.1])
                } else {
                    None
                }
            })
    }

    /// Bilinear covariance `J_a C_in J_bᵀ` in canonical SI units.
    pub(super) fn eval_cov_si(
        &self,
        sens_a: &[(SourceId, f64)],
        sens_b: &[(SourceId, f64)],
    ) -> f64 {
        let (Some(scale_a), Some(scale_b)) =
            (self.projection_scale(sens_a), self.projection_scale(sens_b))
        else {
            return f64::NAN;
        };
        thaum::sum_products(
            self.shared_projections(sens_a, sens_b, scale_a, scale_b)
                .map(|[a, b]| [a, b, scale_a, scale_b]),
        )
    }

    pub(super) fn eval_correlation(
        &self,
        sens_a: &[(SourceId, f64)],
        sens_b: &[(SourceId, f64)],
    ) -> Option<f64> {
        let scale_a = self.projection_scale(sens_a)?;
        let scale_b = self.projection_scale(sens_b)?;
        let std_a = self.projected_norm(sens_a, scale_a);
        let std_b = self.projected_norm(sens_b, scale_b);
        if std_a == 0.0 || std_b == 0.0 || !std_a.is_finite() || !std_b.is_finite() {
            return None;
        }
        let rho = thaum::sum_products(
            self.shared_projections(sens_a, sens_b, scale_a, scale_b)
                .map(|[a, b]| [a / std_a, b / std_b]),
        );
        rho.is_finite().then(|| rho.clamp(-1.0, 1.0))
    }

    pub(super) fn eval_variance_budget(&self, sens: &[(SourceId, f64)]) -> VarianceBudget {
        let std_si = self.eval_std_si(sens);
        let mut budget = VarianceBudget {
            total_variance_si: std_si * std_si,
            standard_uncertainty_si: std_si,
            entries: Vec::new(),
        };
        if !std_si.is_finite() || std_si == 0.0 {
            return budget;
        }

        // Calculate fractions independently of the rounded SI variance:
        // std_si² may be zero or infinite even for a finite nonzero norm.
        let [inv, adjust] = reciprocal_factors(std_si);
        budget.entries.reserve(sens.len());
        for block in sens.chunk_by(|a, b| a.0.registration == b.0.registration) {
            let group = match self.sources[block[0].0.index].block {
                SourceBlockRef::Independent => None,
                SourceBlockRef::Group { group_index, .. } => {
                    let block_scale = self.projection_scale(block).unwrap_or(1.0);
                    let projections = self
                        .projections(block, block_scale)
                        .map(|(_, v)| v)
                        .collect::<Vec<_>>();
                    Some((&self.groups[group_index], block_scale, projections))
                }
            };
            for &(source, sensitivity_si) in block {
                let rec = &self.sources[source.index];
                if sensitivity_si == 0.0 || rec.std_uncertainty_si == 0.0 {
                    continue;
                }
                let u = sensitivity_si * rec.std_uncertainty_si;
                let self_variance_si = u * u;
                let (variance_contribution_si, fraction) = match &group {
                    None => {
                        let frac = if u != 0.0 && u.is_finite() {
                            (u / std_si).powi(2)
                        } else {
                            thaum::sum_products([[
                                sensitivity_si,
                                sensitivity_si,
                                rec.std_uncertainty_si,
                                rec.std_uncertainty_si,
                                inv,
                                inv,
                                adjust,
                                adjust,
                            ]])
                        };
                        (self_variance_si, frac)
                    }
                    Some((g, block_scale, projections)) => {
                        let offset = source.index - g.start_source;
                        let terms = projections.iter().enumerate().map(|(k, &projection)| {
                            let [c, s, f, weight] = g.cov.contribution(offset, sensitivity_si, k);
                            [c, s, f, weight, projection, *block_scale]
                        });
                        let contribution = thaum::sum_products(terms.clone());
                        let fraction =
                            thaum::sum_products(terms.map(|[c, s, f, weight, projection, bs]| {
                                [c, s, f, weight, projection, bs, inv, inv, adjust, adjust]
                            }));
                        (contribution, fraction)
                    }
                };
                budget.entries.push(VarianceContribution {
                    source,
                    label: rec.label.clone(),
                    sensitivity_si,
                    self_variance_si,
                    variance_contribution_si,
                    fraction,
                });
            }
        }
        budget
    }
}
