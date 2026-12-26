//! GUM Supplement 1 (JCGM 101:2008) & Supplement 2 (JCGM 102:2011) Monte Carlo
//! uncertainty propagation.
//!
//! Propagates arbitrary univariate and correlated multivariate input probability
//! distributions through nonlinear measurement models using deterministic
//! Quasi-Monte Carlo (`Sobol`, `Halton`), stratified (`LatinHypercube`), or
//! counter-based pseudo-random (`PseudoRandom`) sampling.
//!
//! Parallel execution via [`cauldrun::WorkScheduler`] partitions trials into
//! deterministic index ranges so [`ExecutionMode::Parallel`] and
//! [`ExecutionMode::Sequential`] produce bit-for-bit identical results.

mod distributions;
mod multivariate;
mod samplers;
mod univariate;

pub use self::distributions::{McDistribution, McInputSet};
pub use self::multivariate::{
    EllipsoidalRegion, HyperRectangularRegion, MultivariateMcReport, multivariate_monte_carlo,
};
pub use self::samplers::{AdaptiveConfig, ExecutionMode, MonteCarloConfig, SamplingStrategy};
pub use self::univariate::{
    AdaptiveMonteCarloReport, MonteCarloReport, adaptive_monte_carlo, monte_carlo,
};
