//! Second-order GUM nonlinear curvature uncertainty propagation via [`HyperDual`].
//!
//! For a smooth scalar output `y = f(x)` around mean `μ` with input covariance `C`,
//! exact first-order gradient `g = ∇f(μ)` and symmetric Hessian `H = ∇²f(μ)` yield
//! the second-order Gaussian moment approximation (JCGM 100:2008 §5.1.2):
//! - Mean bias: `Δμ = ½ tr(H C)`
//! - First-order variance: `v₁ = gᵀ C g`
//! - Second-order curvature variance: `v_curv = ½ tr((H C)²)`
//! - Combined second-order standard uncertainty: `u₂ = √(v₁ + v_curv)`

use std::fmt;

use thaum::{Coordinate, QuantitySpace, RealScalar};
use thaum_autodiff::{DifferentiationError, HyperDual, hessian, hessian_dynamic};

use crate::{SourceId, UncertainValue, UncertaintyError, UncertaintyModel};

/// Result of second-order GUM curvature propagation for a scalar output of kind `Q`.
#[must_use]
pub struct SecondOrderResult<Q: UncertainValue> {
    /// First-order nominal evaluation `f(μ)`.
    pub first_order_nominal: Q,
    /// Second-order curvature-corrected mean `f(μ) + ½ tr(H C)`.
    pub corrected_mean: Q,
    /// Mean bias `½ tr(H C)` as a typed difference.
    pub mean_bias: Q::Difference,
    /// First-order standard uncertainty `√(gᵀ C g)` as a typed difference.
    pub first_order_std: Q::Difference,
    /// Second-order standard uncertainty `√(gᵀ C g + ½ tr((H C)²))` as a typed difference.
    pub second_order_std: Q::Difference,
    /// Curvature variance term `½ tr((H C)²)` in squared canonical SI units.
    pub curvature_variance_si: f64,
}

impl<Q: UncertainValue> Clone for SecondOrderResult<Q> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<Q: UncertainValue> Copy for SecondOrderResult<Q> {}

impl<Q: UncertainValue + fmt::Debug> fmt::Debug for SecondOrderResult<Q>
where
    Q::Difference: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecondOrderResult")
            .field("first_order_nominal", &self.first_order_nominal)
            .field("corrected_mean", &self.corrected_mean)
            .field("mean_bias", &self.mean_bias)
            .field("first_order_std", &self.first_order_std)
            .field("second_order_std", &self.second_order_std)
            .field("curvature_variance_si", &self.curvature_variance_si)
            .finish()
    }
}

impl<Q: UncertainValue + PartialEq> PartialEq for SecondOrderResult<Q>
where
    Q::Difference: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.first_order_nominal == other.first_order_nominal
            && self.corrected_mean == other.corrected_mean
            && self.mean_bias == other.mean_bias
            && self.first_order_std == other.first_order_std
            && self.second_order_std == other.second_order_std
            && self.curvature_variance_si == other.curvature_variance_si
    }
}

impl<Q: UncertainValue> SecondOrderResult<Q> {
    /// First-order nominal evaluation `f(μ)`.
    #[inline]
    #[must_use]
    pub const fn first_order_nominal(&self) -> Q {
        self.first_order_nominal
    }

    /// Second-order curvature-corrected mean `f(μ) + ½ tr(H C)`.
    #[inline]
    #[must_use]
    pub const fn corrected_mean(&self) -> Q {
        self.corrected_mean
    }

    /// Mean bias `½ tr(H C)` as a typed difference.
    #[inline]
    #[must_use]
    pub const fn mean_bias(&self) -> Q::Difference {
        self.mean_bias
    }

    /// First-order standard uncertainty `√(gᵀ C g)` as a typed difference.
    #[inline]
    #[must_use]
    pub const fn first_order_std(&self) -> Q::Difference {
        self.first_order_std
    }

    /// Second-order standard uncertainty `√(gᵀ C g + ½ tr((H C)²))` as a typed difference.
    #[inline]
    #[must_use]
    pub const fn second_order_std(&self) -> Q::Difference {
        self.second_order_std
    }

    /// Curvature variance term `½ tr((H C)²)` in squared canonical SI units.
    #[inline]
    #[must_use]
    pub const fn curvature_variance_si(&self) -> f64 {
        self.curvature_variance_si
    }
}

fn assemble_second_order<Q: UncertainValue>(
    model: &UncertaintyModel,
    sources: &[SourceId],
    value_si: f64,
    gradient: &[f64],
    hessian_entry: impl Fn(usize, usize) -> f64,
) -> Result<SecondOrderResult<Q>, UncertaintyError> {
    let n = sources.len();

    if !value_si.is_finite() || gradient.iter().any(|g| !g.is_finite()) {
        return Err(UncertaintyError::NonFiniteCurvature);
    }

    let mut cov = vec![0.0_f64; n * n];

    for i in 0..n {
        for j in 0..n {
            let c_ij = model
                .source_covariance_si(sources[i], sources[j])
                .ok_or(UncertaintyError::UnknownSource)?;

            if !c_ij.is_finite() {
                return Err(UncertaintyError::NonFiniteCurvature);
            }

            cov[i * n + j] = c_ij;
        }
    }

    // M = H * C, where M[i, k] = sum_j H[i, j] * C[j, k].
    let mut hc = vec![0.0_f64; n * n];
    let mut trace_hc = 0.0_f64;

    for i in 0..n {
        for k in 0..n {
            let mut sum = 0.0_f64;

            for j in 0..n {
                let h_ij = hessian_entry(i, j);
                if !h_ij.is_finite() {
                    return Err(UncertaintyError::NonFiniteCurvature);
                }

                sum += h_ij * cov[j * n + k];
            }

            if !sum.is_finite() {
                return Err(UncertaintyError::NonFiniteCurvature);
            }

            hc[i * n + k] = sum;
        }

        trace_hc += hc[i * n + i];
    }

    let mut v1_raw = 0.0_f64;

    for i in 0..n {
        let mut row_dot = 0.0_f64;

        for j in 0..n {
            row_dot += cov[i * n + j] * gradient[j];
        }

        v1_raw += gradient[i] * row_dot;
    }

    let mut trace_hc_sq = 0.0_f64;

    for i in 0..n {
        for k in 0..n {
            trace_hc_sq += hc[i * n + k] * hc[k * n + i];
        }
    }

    let mean_bias_si = 0.5 * trace_hc;
    let corrected_mean_si = value_si + mean_bias_si;
    let curvature_variance_raw = 0.5 * trace_hc_sq;

    if !mean_bias_si.is_finite()
        || !corrected_mean_si.is_finite()
        || !v1_raw.is_finite()
        || !curvature_variance_raw.is_finite()
    {
        return Err(UncertaintyError::NonFiniteCurvature);
    }

    let v1 = v1_raw.max(0.0);
    let curvature_variance_si = curvature_variance_raw.max(0.0);
    let v2 = v1 + curvature_variance_si;

    if !v2.is_finite() {
        return Err(UncertaintyError::NonFiniteCurvature);
    }

    let first_order_std_si = v1.sqrt();
    let second_order_std_si = v2.sqrt();

    let first_order_nominal = Q::from_nominal_si_f64(value_si);
    let corrected_mean = Q::from_nominal_si_f64(corrected_mean_si);
    let mean_bias = Q::Difference::from_si(<Q::Scalar as RealScalar>::from_f64(mean_bias_si));
    let first_order_std =
        Q::Difference::from_si(<Q::Scalar as RealScalar>::from_f64(first_order_std_si));
    let second_order_std =
        Q::Difference::from_si(<Q::Scalar as RealScalar>::from_f64(second_order_std_si));

    if !first_order_nominal.nominal_si_f64().is_finite()
        || !corrected_mean.nominal_si_f64().is_finite()
        || !mean_bias.into_si().to_f64().is_finite()
        || !first_order_std.into_si().to_f64().is_finite()
        || !second_order_std.into_si().to_f64().is_finite()
    {
        return Err(UncertaintyError::NonFiniteCurvature);
    }

    Ok(SecondOrderResult {
        first_order_nominal,
        corrected_mean,
        mean_bias,
        first_order_std,
        second_order_std,
        curvature_variance_si,
    })
}

impl UncertaintyModel {
    /// Propagate second-order GUM nonlinear curvature uncertainty through a scalar
    /// model `model_fn` evaluated via [`HyperDual`] automatic differentiation.
    ///
    /// Each `(SourceId, f64)` entry in `inputs` identifies a registered source in
    /// `self` together with its canonical SI nominal value.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::DimensionMismatch`] if `inputs` is empty,
    /// [`UncertaintyError::UnknownSource`] if any [`SourceId`] does not belong to `self`,
    /// [`UncertaintyError::NonFinite`] if any input nominal value is not finite, or
    /// [`UncertaintyError::NonFiniteCurvature`] if `model_fn` produces a non-finite
    /// value, gradient, Hessian, mean bias, or variance (or disagrees across AD passes).
    pub fn propagate_second_order<Q: UncertainValue>(
        &self,
        inputs: &[(SourceId, f64)],
        model_fn: impl Fn(&[HyperDual<f64>]) -> HyperDual<f64>,
    ) -> Result<SecondOrderResult<Q>, UncertaintyError> {
        if inputs.is_empty() {
            return Err(UncertaintyError::DimensionMismatch);
        }

        let mut sources = Vec::with_capacity(inputs.len());
        let mut nominals = Vec::with_capacity(inputs.len());

        for &(id, nominal) in inputs {
            if self.source(id).is_none() {
                return Err(UncertaintyError::UnknownSource);
            }

            if !nominal.is_finite() {
                return Err(UncertaintyError::NonFinite);
            }

            sources.push(id);
            nominals.push(nominal);
        }

        let diff = hessian_dynamic(model_fn, &nominals).map_err(|err| match err {
            DifferentiationError::EmptySpace => UncertaintyError::DimensionMismatch,
            _ => UncertaintyError::NonFiniteCurvature,
        })?;

        assemble_second_order(self, &sources, diff.value, &diff.gradient, |i, j| {
            diff.entry(i, j)
        })
    }

    /// Propagate second-order GUM nonlinear curvature uncertainty over a typed
    /// [`QuantitySpace`] `S`, pairing `sources` with the canonical SI coordinates of
    /// `nominal_state`.
    ///
    /// # Errors
    ///
    /// Returns [`UncertaintyError::DimensionMismatch`] if `S::DIMENSION == 0`,
    /// [`UncertaintyError::UnknownSource`] if any [`SourceId`] in `sources` does not
    /// belong to `self`, [`UncertaintyError::NonFinite`] if any coordinate of
    /// `nominal_state` is not finite, or [`UncertaintyError::NonFiniteCurvature`] if
    /// `model_fn` produces a non-finite value, gradient, Hessian, mean bias, or variance
    /// (or disagrees across AD passes).
    pub fn propagate_second_order_space<S, Q>(
        &self,
        sources: S::Array<SourceId>,
        nominal_state: S,
        model_fn: impl Fn(S::Array<HyperDual<f64>>) -> HyperDual<f64>,
    ) -> Result<SecondOrderResult<Q>, UncertaintyError>
    where
        S: QuantitySpace<Scalar = f64>,
        Q: UncertainValue,
    {
        if S::DIMENSION == 0 {
            return Err(UncertaintyError::DimensionMismatch);
        }

        let source_slice = sources.as_ref();

        for &id in source_slice {
            if self.source(id).is_none() {
                return Err(UncertaintyError::UnknownSource);
            }
        }

        let coords = nominal_state.into_coordinates();

        if !coords.as_ref().iter().all(|x| x.is_finite()) {
            return Err(UncertaintyError::NonFinite);
        }

        let state = S::from_coordinates(coords);
        let diff = hessian::<S, f64>(model_fn, state).map_err(|err| match err {
            DifferentiationError::EmptySpace => UncertaintyError::DimensionMismatch,
            _ => UncertaintyError::NonFiniteCurvature,
        })?;

        assemble_second_order(
            self,
            source_slice,
            diff.value,
            diff.gradient_si.as_ref(),
            |i, j| diff.entry_si(i, j),
        )
    }
}
