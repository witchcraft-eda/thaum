#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![forbid(unsafe_code)]
//! Typed temperature- and frequency-dependent foundry conductor, causal dielectric, and
//! semiconductor material laws.
//!
//! `thaum-materials` provides validated, unit-checked physical material models designed for
//! electromagnetic, interconnect, RF, and electro-thermal simulation in pure `#![no_std]` Rust:
//!
//! - [`conductors`]: Matthiessen + residual resistivity ratio (RRR) conductor resistivity laws,
//!   skin depth, smooth and rough surface impedance (`SurfaceRoughnessModel::HammerstadJensen`,
//!   `SurfaceRoughnessModel::HuraySnowball`, and stack-allocated
//!   `SurfaceRoughnessModel::HurayDistribution` with causal inductive excess reactance).
//! - [`dielectrics`]: Wideband causal [`DjordjevicSarkarDielectric`] models calibrated to foundry
//!   IC dielectrics and high-speed PCB laminates, with built-in numerical Kramers–Kronig
//!   Hilbert-transform verification.
//! - [`semiconductors`]: Power-law [`SemiconductorThermalModel`] (with SiGe alloy thermal
//!   resistivity bowing), [`VarshniBandgapModel`] with exact temperature derivatives, and the
//!   bundled [`SemiconductorMaterial`] presets.
//!
//! # Quick start
//!
//! ```
//! use thaum::f64::*;
//! use thaum_materials::{
//!     ConductorModel, DjordjevicSarkarDielectric, SemiconductorMaterial, SurfaceRoughnessModel,
//! };
//!
//! let copper = ConductorModel::copper();
//! let delta = copper.skin_depth(1.0 * gigahertz, celsius.at(20.0))?;
//! assert!((delta.in_unit(micrometer) - 2.062).abs() < 0.01);
//!
//! let roughness = SurfaceRoughnessModel::hammerstad_jensen(0.5 * micrometer)?;
//! let z_rough = roughness.surface_impedance(&copper, 10.0 * gigahertz, kelvin.at(300.0))?;
//! assert!(z_rough.resistance > copper.smooth_surface_impedance(10.0 * gigahertz, kelvin.at(300.0))?.resistance);
//!
//! let ro4350b = DjordjevicSarkarDielectric::rogers_ro4350b();
//! let eps = ro4350b.relative_permittivity(10.0 * gigahertz)?;
//! assert!((eps.real - 3.48).abs() < 1e-12);
//!
//! let gan = SemiconductorMaterial::gan();
//! assert!((gan.bandgap_ev(kelvin.at(300.0))? - 3.44).abs() < 0.01);
//! # Ok::<(), thaum_materials::MaterialError>(())
//! ```

pub mod conductors;
pub mod dielectrics;
pub mod semiconductors;

pub use conductors::{
    ConductorModel, HurayTier, MAX_HURAY_TIERS, SurfaceImpedance, SurfaceRoughnessModel,
};
pub use dielectrics::{ComplexRelativePermittivity, DjordjevicSarkarDielectric};
pub use semiconductors::{SemiconductorMaterial, SemiconductorThermalModel, VarshniBandgapModel};

/// Errors produced when validating material parameters or evaluating physical laws outside their
/// valid domain.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum MaterialError {
    /// A parameter or evaluation input was `NaN` or infinite.
    #[error("parameter `{name}` must be finite")]
    NonFiniteParameter {
        /// Name of the non-finite parameter.
        name: &'static str,
    },

    /// A physical parameter violated its required positivity or domain constraint.
    #[error("parameter `{name}` is outside its valid physical domain")]
    InvalidParameter {
        /// Name of the invalid parameter.
        name: &'static str,
    },

    /// Temperature was non-finite or outside the law's valid thermodynamic range.
    #[error("temperature is outside the valid thermodynamic range for this model")]
    InvalidTemperature,

    /// Frequency was non-finite or not strictly positive.
    #[error("frequency must be finite and strictly positive")]
    InvalidFrequency,

    /// Lower/upper transition frequencies were non-finite, non-positive, or not strictly ordered
    /// (`f_low < f_high`).
    #[error("frequency range must be finite and strictly ordered (0 < f_low < f_high)")]
    InvalidFrequencyRange,

    /// Dielectric parameters violate passivity or Kramers–Kronig causality (`eps_inf < 1.0`,
    /// `delta_eps < 0.0`, or negative loss tangent).
    #[error("dielectric parameters violate passivity or Kramers-Kronig causality")]
    NonCausalModel,

    /// Alloy mole fraction was non-finite or outside the closed interval `[0.0, 1.0]`.
    #[error("alloy mole fraction {fraction} must be finite and within [0.0, 1.0]")]
    InvalidAlloyFraction {
        /// The out-of-range alloy fraction.
        fraction: f64,
    },

    /// Multi-tier Huray distribution exceeded the stack-allocated tier capacity.
    #[error("Huray distribution tier count {count} exceeds maximum supported tiers ({max})")]
    TooManyHurayTiers {
        /// Number of tiers supplied.
        count: usize,
        /// Maximum supported tier count.
        max: usize,
    },

    /// Intermediate or final evaluation overflowed or underflowed to a non-finite value.
    #[error("material law evaluation overflowed the representable floating-point range")]
    NumericalOverflow,
}

pub(crate) fn ensure_finite(value: f64, name: &'static str) -> Result<f64, MaterialError> {
    if !value.is_finite() {
        return Err(MaterialError::NonFiniteParameter { name });
    }

    Ok(value)
}

pub(crate) fn ensure_positive(value: f64, name: &'static str) -> Result<f64, MaterialError> {
    let v = ensure_finite(value, name)?;

    if v <= 0.0 {
        return Err(MaterialError::InvalidParameter { name });
    }

    Ok(v)
}

pub(crate) fn ensure_non_negative(value: f64, name: &'static str) -> Result<f64, MaterialError> {
    let v = ensure_finite(value, name)?;

    if v < 0.0 {
        return Err(MaterialError::InvalidParameter { name });
    }

    Ok(v)
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}
