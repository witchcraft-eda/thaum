//! JCGM 100:2008 (GUM) Annex H.2 simultaneous measurement of resistance,
//! reactance, and impedance from correlated `(V, I, phi)` observations.
//!
//! Computes sample means and the `3 x 3` covariance matrix of the means from
//! GUM Table H.2, propagates correlated uncertainty through `Z = V / I`,
//! `R = Z cos(phi)`, and `X = Z sin(phi)`, and verifies agreement with GUM
//! Table H.4 along with output covariances, 95% confidence intervals, and
//! correlated variance budgets.

use std::error::Error;

use thaum::f64::*;
use thaum::uncertainty::{ConfidenceInterval, Uncertain, UncertaintyModel, VarianceBudget};

struct ImpedanceSummary {
    name: &'static str,
    nominal: Resistance,
    std_uncertainty: Resistance,
    ci95: ConfidenceInterval<Resistance>,
    budget: VarianceBudget,
}

struct GumAnnexH2Report {
    outputs: [ImpedanceSummary; 3],
    corr_rx: f64,
    corr_rz: f64,
    corr_xz: f64,
    cov_out_si: [[f64; 3]; 3],
    hypot_cancellation_err: Resistance,
}

fn sample_covariance_of_mean<const M: usize>(series: &[&[f64]; M]) -> ([f64; M], [[f64; M]; M]) {
    let n = series[0].len();

    assert!(n >= 2);

    let mut means = [0.0_f64; M];

    for (mean, xs) in means.iter_mut().zip(series.iter()) {
        assert_eq!(xs.len(), n);
        *mean = xs.iter().sum::<f64>() / (n as f64);
    }

    let denom = (n * (n - 1)) as f64;
    let mut cov = [[0.0_f64; M]; M];

    for p in 0..M {
        for q in p..M {
            let sum: f64 = series[p]
                .iter()
                .zip(series[q].iter())
                .map(|(&xp, &xq)| (xp - means[p]) * (xq - means[q]))
                .sum();
            let entry = sum / denom;

            cov[p][q] = entry;
            cov[q][p] = entry;
        }
    }

    (means, cov)
}

fn verify_gum_annex_h2() -> Result<GumAnnexH2Report, Box<dyn Error>> {
    // Five simultaneous observations from JCGM 100:2008 Table H.2.
    let v_obs = [5.007, 4.994, 5.005, 4.990, 4.999];
    let i_obs_ma = [19.663, 19.639, 19.640, 19.685, 19.678];
    let i_obs_a = i_obs_ma.map(|ma| ma * 1e-3);
    let phi_obs = [1.0456, 1.0438, 1.0468, 1.0428, 1.0433];

    let (means, cov_in) = sample_covariance_of_mean(&[&v_obs, &i_obs_a, &phi_obs]);

    let mut model = UncertaintyModel::new();
    let ids = model.correlated_sources(["V", "I", "phi"], cov_in)?;

    let v: Uncertain<Voltage> = model.bind_source_si(means[0] * volt, ids[0])?;
    let i: Uncertain<Current> = model.bind_source_si(means[1] * ampere, ids[1])?;
    let phi: Uncertain<Angle> = model.bind_source_si(means[2] * radian, ids[2])?;

    let (sin_phi, cos_phi) = phi.sin_cos();
    let z: Uncertain<Resistance> = &v / &i;
    let r: Uncertain<Resistance> = &z * &cos_phi;
    let x: Uncertain<Resistance> = &z * &sin_phi;

    let u_r = r.standard_uncertainty(&model);
    let u_x = x.standard_uncertainty(&model);
    let u_z = z.standard_uncertainty(&model);

    let corr_rx = r.correlation(&model, &x).ok_or("missing R-X correlation")?;
    let corr_rz = r.correlation(&model, &z).ok_or("missing R-Z correlation")?;
    let corr_xz = x.correlation(&model, &z).ok_or("missing X-Z correlation")?;

    // Agreement with JCGM 100:2008 Table H.4.
    assert!((r.nominal().in_unit(ohm) - 127.732).abs() < 0.001);
    assert!((u_r.in_unit(ohm) - 0.071).abs() < 0.001);
    assert!((x.nominal().in_unit(ohm) - 219.847).abs() < 0.001);
    assert!((u_x.in_unit(ohm) - 0.296).abs() < 0.001);
    assert!((z.nominal().in_unit(ohm) - 254.260).abs() < 0.001);
    assert!((u_z.in_unit(ohm) - 0.236).abs() < 0.001);
    assert!((corr_rx - (-0.588)).abs() < 0.001);
    assert!((corr_rz - (-0.485)).abs() < 0.001);
    assert!((corr_xz - 0.993).abs() < 0.001);

    let uncertain_outputs = [r.clone(), x.clone(), z.clone()];
    let cov_matrix = model.covariance_matrix_si(&uncertain_outputs);

    assert_eq!(cov_matrix.shape(), (3, 3));

    let mut cov_out_si = [[0.0_f64; 3]; 3];

    for (a, out_a) in uncertain_outputs.iter().enumerate() {
        assert!(cov_matrix[(a, a)] > 0.0);

        for (b, out_b) in uncertain_outputs.iter().enumerate() {
            let entry = cov_matrix[(a, b)];

            assert!((entry - out_a.covariance_si(&model, out_b)).abs() < 1e-14);
            assert!((entry - cov_matrix[(b, a)]).abs() < 1e-15);
            cov_out_si[a][b] = entry;
        }
    }

    // Joint 3x3 output covariance must remain symmetric positive semidefinite.
    UncertaintyModel::new().correlated_sources(["R", "X", "Z"], &cov_matrix)?;

    let ci_r = r.confidence_interval(&model, 0.95)?;
    let ci_x = x.confidence_interval(&model, 0.95)?;
    let ci_z = z.confidence_interval(&model, 0.95)?;

    for (out, ci) in [(&r, &ci_r), (&x, &ci_x), (&z, &ci_z)] {
        assert!(ci.contains(out.nominal()));
        assert!((ci.coverage_factor - 1.959_964).abs() < 1e-5);
    }

    let budget_r = r.variance_budget(&model);
    let budget_x = x.variance_budget(&model);
    let budget_z = z.variance_budget(&model);

    for budget in [&budget_r, &budget_x, &budget_z] {
        let frac_sum: f64 = budget.entries().iter().map(|e| e.fraction).sum();

        assert!((frac_sum - 1.0).abs() < 1e-12);
    }

    // Exact shared-source cancellation: hypot(R, X) == Z.
    let hypot_cancellation_err = (&r.hypot(&x) - &z).standard_uncertainty(&model);

    assert!(hypot_cancellation_err.in_unit(ohm) < 1e-12);

    Ok(GumAnnexH2Report {
        outputs: [
            ImpedanceSummary {
                name: "R",
                nominal: r.nominal(),
                std_uncertainty: u_r,
                ci95: ci_r,
                budget: budget_r,
            },
            ImpedanceSummary {
                name: "X",
                nominal: x.nominal(),
                std_uncertainty: u_x,
                ci95: ci_x,
                budget: budget_x,
            },
            ImpedanceSummary {
                name: "Z",
                nominal: z.nominal(),
                std_uncertainty: u_z,
                ci95: ci_z,
                budget: budget_z,
            },
        ],
        corr_rx,
        corr_rz,
        corr_xz,
        cov_out_si,
        hypot_cancellation_err,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let report = verify_gum_annex_h2()?;

    println!("JCGM 100:2008 (GUM) Annex H.2 — Correlated Impedance Measurement");
    println!(
        "{:<4} {:>10} {:>10} {:>26}   Variance budget",
        "Qty", "Nominal", "u_c", "95% CI (k = 1.960)",
    );

    for item in &report.outputs {
        let terms: Vec<String> = item
            .budget
            .entries()
            .iter()
            .map(|e| format!("{}:{:+.1}%", e.label, 100.0 * e.fraction))
            .collect();

        println!(
            "{:<4} {:>7.3} Ω {:>7.3} Ω   [{:.3}, {:.3}] Ω   {}",
            item.name,
            item.nominal.in_unit(ohm),
            item.std_uncertainty.in_unit(ohm),
            item.ci95.lower.in_unit(ohm),
            item.ci95.upper.in_unit(ohm),
            terms.join("  "),
        );
    }

    println!(
        "Output correlations: r(R, X) = {:+.3}, r(R, Z) = {:+.3}, r(X, Z) = {:+.3}",
        report.corr_rx, report.corr_rz, report.corr_xz,
    );
    println!(
        "Output covariance diagonal [Ω²]: Var(R) = {:.6}, Var(X) = {:.6}, Var(Z) = {:.6}",
        report.cov_out_si[0][0], report.cov_out_si[1][1], report.cov_out_si[2][2],
    );
    println!(
        "Shared-source check u(hypot(R, X) - Z) = {:.3e} Ω",
        report.hypot_cancellation_err.in_unit(ohm),
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gum_annex_h2_matches_table_h4() {
        let report = verify_gum_annex_h2().expect("GUM Annex H.2 verification failed");

        assert!((report.outputs[0].nominal.in_unit(ohm) - 127.732).abs() < 0.001);
        assert!((report.outputs[0].std_uncertainty.in_unit(ohm) - 0.071).abs() < 0.001);
        assert!((report.outputs[1].nominal.in_unit(ohm) - 219.847).abs() < 0.001);
        assert!((report.outputs[1].std_uncertainty.in_unit(ohm) - 0.296).abs() < 0.001);
        assert!((report.outputs[2].nominal.in_unit(ohm) - 254.260).abs() < 0.001);
        assert!((report.outputs[2].std_uncertainty.in_unit(ohm) - 0.236).abs() < 0.001);
        assert!((report.corr_rx - (-0.588)).abs() < 0.001);
        assert!((report.corr_rz - (-0.485)).abs() < 0.001);
        assert!((report.corr_xz - 0.993).abs() < 0.001);
        assert!(report.hypot_cancellation_err.in_unit(ohm) < 1e-12);
    }
}
