//! Streaming and iterator reductions for quantities and composite values.

mod macros;
pub(crate) use macros::default_sum;

pub use broomstick_sum::{
    Accumulable, BlockedNeumaier, Kahan, Naive, Neumaier, SumAlgorithm, WideNeumaier,
};

/// Streaming typed accumulation, using [`Neumaier`] by default.
/// Keep the accumulator across updates to retain their rounding corrections.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::accumulation::*;
/// use thaum::f64::*;
///
/// let mut sum = Accumulator::<Force>::new();
/// let mut sequential = Accumulator::<Force>::with_algorithm(Naive);
///
/// for force in [1e16 * newton, 1.0 * newton, -1e16 * newton] {
///     sum.add(force);
///     sequential.add(force);
/// }
///
/// assert_eq!(sum.total(), 1.0 * newton);
/// assert_eq!(sequential.total(), Force::ZERO);
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::accumulation::*;
/// use thaum::f64::*;
///
/// let mut total = Accumulator::<Force>::new();
/// total.add(1.0 * joule);
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::accumulation::*;
/// use thaum::f64::*;
///
/// let _ = Accumulator::<Temperature>::new();
/// ```
pub use broomstick_sum::Accumulator;

/// Select a summation algorithm while inferring the owned output from the input.
/// The standard [`Iterator::sum`] uses [`Neumaier`] for supported
/// library types.
/// Primitive floats keep their standard-library `Sum` implementation. Integer
/// components use their ordinary addition under every policy.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::accumulation::*;
/// use thaum::f32::*;
///
/// let values = [1e8 * newton, 1.0 * newton, -1e8 * newton];
/// let total: Force = values.iter().sum();
///
/// assert_eq!(total, values.iter().sum_with::<Neumaier>());
/// assert_eq!(values.into_iter().sum_with::<Naive>(), Force::ZERO);
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::accumulation::*;
/// use thaum::f64::*;
///
/// struct Body;
/// impl Frame for Body {}
///
/// struct World;
/// impl Frame for World {}
///
/// let body = Body::vector([1.0, 2.0, 3.0] * newton);
/// let world = World::vector([1.0, 2.0, 3.0] * newton);
/// let _ = [body, world].into_iter().sum_with::<Neumaier>();
/// ```
///
pub use broomstick_sum::SumExt;
