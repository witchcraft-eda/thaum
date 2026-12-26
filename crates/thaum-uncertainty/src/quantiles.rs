//! Exact standard normal and Student-*t* quantile functions and GUM coverage factors.
//!
//! Backed by `broomstick-core` special functions and `broomstick-stats` continuous
//! distributions with full IEEE 754 `f64` precision across the open interval `(0, 1)`
//! and arbitrary positive real degrees of freedom `ν ∈ (0, +∞]`.

use std::f64::consts::SQRT_2;

use broomstick_core::special::{betaincinv, erfinv, normal_inv_cdf as core_normal_inv_cdf};
use broomstick_stats::{ContinuousDistribution, Normal, StudentT};

use crate::UncertaintyError;

/// Threshold above which `1.0 - x_beta` in `StudentT::quantile` begins to lose precision
/// and the four-term Cornish–Fisher expansion is exact to `< 1e-15` relative error.
const LARGE_DOF_THRESHOLD: f64 = 1.0e6;

/// Four-term Cornish–Fisher asymptotic expansion of `t_{p, dof}` for `dof >= 1e6`.
///
/// Odd in `z`, preserving exact sign symmetry `t(1 - p, dof) = -t(p, dof)`, and avoids
/// catastrophic cancellation in `1 - I^{-1}(dof / 2, 1/2)` as `dof -> +∞`.
fn cornish_fisher_student_t(z: f64, dof: f64) -> Result<f64, UncertaintyError> {
    let z2 = z * z;
    let inv_dof = 1.0 / dof;

    let g1 = z * (z2 + 1.0) / 4.0;
    let g2 = z * (5.0 * z2 * z2 + 16.0 * z2 + 3.0) / 96.0;
    let g3 = z * (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) / 384.0;
    let g4 = z * ((((79.0 * z2 + 776.0) * z2 + 1482.0) * z2 - 1920.0) * z2 - 945.0) / 92_160.0;

    let t = z + inv_dof * (g1 + inv_dof * (g2 + inv_dof * (g3 + inv_dof * g4)));

    t.is_finite()
        .then_some(t)
        .ok_or(UncertaintyError::NonFinite)
}

/// Two-sided standard normal coverage factor `k_p = Φ⁻¹((1 + confidence) / 2)` evaluated
/// without cancellation at both tiny and near-unity confidence levels.
fn normal_coverage_factor(confidence: f64) -> Result<f64, UncertaintyError> {
    let k = if confidence <= 0.5 {
        SQRT_2 * erfinv(confidence)
    } else {
        -core_normal_inv_cdf(0.5 * (1.0 - confidence))
    };

    k.is_finite()
        .then_some(k)
        .ok_or(UncertaintyError::NonFinite)
}

/// Inverse standard normal cumulative distribution function `Φ⁻¹(p)` for `0 < p < 1`.
///
/// Delegates to `broomstick-stats` / `broomstick-core`, retaining full `f64` accuracy
/// down into extreme subnormal tails.
///
/// # Errors
///
/// Returns [`UncertaintyError::InvalidConfidence`] if `p` is not finite or does not satisfy
/// `0.0 < p < 1.0`, or [`UncertaintyError::NonFinite`] if the evaluated quantile is not finite.
pub fn normal_inv_cdf(p: f64) -> Result<f64, UncertaintyError> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(UncertaintyError::InvalidConfidence);
    }

    if p == 0.5 {
        return Ok(0.0);
    }

    let z = Normal::standard()
        .quantile(p)
        .map_err(|_| UncertaintyError::InvalidConfidence)?;

    z.is_finite()
        .then_some(z)
        .ok_or(UncertaintyError::NonFinite)
}

/// Inverse Student-*t* cumulative distribution function `t_{p, ν}` for `0 < p < 1`
/// and positive real degrees of freedom `ν ∈ (0, +∞]`.
///
/// Accepts fractional effective degrees of freedom (such as Welch–Satterthwaite
/// `ν_eff`) and reduces to [`normal_inv_cdf`] when `dof` is `+∞`.
///
/// # Errors
///
/// Returns [`UncertaintyError::InvalidConfidence`] if `p` is not finite or outside `(0, 1)`,
/// [`UncertaintyError::InvalidDegreesOfFreedom`] if `dof` is `NaN` or `<= 0.0`, or
/// [`UncertaintyError::NonFinite`] if the quantile overflows `f64`.
pub fn student_t_inv_cdf(p: f64, dof: f64) -> Result<f64, UncertaintyError> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(UncertaintyError::InvalidConfidence);
    }

    if dof.is_nan() || dof <= 0.0 {
        return Err(UncertaintyError::InvalidDegreesOfFreedom);
    }

    if dof.is_infinite() {
        return normal_inv_cdf(p);
    }

    if p == 0.5 {
        return Ok(0.0);
    }

    if dof >= LARGE_DOF_THRESHOLD {
        let z = core_normal_inv_cdf(p);

        return cornish_fisher_student_t(z, dof);
    }

    let dist = StudentT::new(dof).map_err(|_| UncertaintyError::InvalidDegreesOfFreedom)?;
    let t = dist
        .quantile(p)
        .map_err(|_| UncertaintyError::InvalidConfidence)?;

    t.is_finite()
        .then_some(t)
        .ok_or(UncertaintyError::NonFinite)
}

/// Two-sided GUM coverage factor `k_p = t_{(1 + confidence) / 2, ν}` for confidence
/// level `confidence ∈ (0, 1)` and degrees of freedom `dof ∈ (0, +∞]`.
///
/// For `dof = f64::INFINITY`, returns the standard normal two-sided quantile
/// (for example `k_0.95 ≈ 1.959963984540054`).
///
/// # Errors
///
/// Returns [`UncertaintyError::InvalidConfidence`] if `confidence` is not finite or outside
/// `(0, 1)`, [`UncertaintyError::InvalidDegreesOfFreedom`] if `dof` is `NaN` or `<= 0.0`,
/// or [`UncertaintyError::NonFinite`] if the resulting coverage factor overflows `f64`.
pub fn coverage_factor(confidence: f64, dof: f64) -> Result<f64, UncertaintyError> {
    if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return Err(UncertaintyError::InvalidConfidence);
    }

    if dof.is_nan() || dof <= 0.0 {
        return Err(UncertaintyError::InvalidDegreesOfFreedom);
    }

    if dof.is_infinite() {
        return normal_coverage_factor(confidence);
    }

    if dof >= LARGE_DOF_THRESHOLD {
        let z = normal_coverage_factor(confidence)?;

        return cornish_fisher_student_t(z, dof);
    }

    if confidence > 0.5 {
        // Compute from the lower tail `0.5 * (1 - confidence)` so `1 + confidence`
        // does not lose precision near unity (e.g. confidence = 0.999).
        let tail_p = 0.5 * (1.0 - confidence);
        let dist = StudentT::new(dof).map_err(|_| UncertaintyError::InvalidDegreesOfFreedom)?;
        let neg_k = dist
            .quantile(tail_p)
            .map_err(|_| UncertaintyError::InvalidConfidence)?;
        let k = -neg_k;

        return k
            .is_finite()
            .then_some(k)
            .ok_or(UncertaintyError::NonFinite);
    }

    // For `confidence <= 0.5`, invert the central beta CDF `I_y(1/2, dof / 2) = confidence`
    // directly where `y = t^2 / (dof + t^2)` to avoid cancellation near `p = 0.5`.
    let y_beta = betaincinv(0.5, 0.5 * dof, confidence);
    let k = (dof * y_beta / (1.0 - y_beta)).sqrt();

    k.is_finite()
        .then_some(k)
        .ok_or(UncertaintyError::NonFinite)
}
