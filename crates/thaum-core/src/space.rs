/// Usually implemented through `#[derive(QuantitySpace)]`.
///
/// The derive supports concrete, nonempty structs with named scalar, vector, or
/// nested linear fields of one precision. An optional `#[quantity_space(rate = RateName)]` generates a
/// rate struct with matching field names, arithmetic, and rate-times-time
/// integration. Registered rate kinds are preferred; other linear kinds use
/// `PerSecond`. The derive and `quantity_space!` share this coordinate machinery.
/// Affine fields require the separate `StateSpace` update contract.
/// For a renamed dependency, add `#[quantity_space(crate = dependency_name)]`;
/// this can be combined with `rate = RateName`.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// use thaum::QuantitySpace;
/// use thaum::differentiation::PerSecond;
/// #[derive(Clone, Copy, QuantitySpace)]
/// #[quantity_space(rate = Rate)]
/// struct Heater { power: Power }
/// let rate = Rate { power: PerSecond::over(4.0 * watt, 2.0 * second) };
/// assert_eq!((rate * (3.0 * second)).power, 6.0 * watt);
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::QuantitySpace;
/// #[derive(QuantitySpace)]
/// struct MixedPrecision { x: thaum::f64::Length, y: thaum::f32::Length }
/// ```
pub use thaum_model::QuantitySpace;
pub use thaum_model::{RateFactor, RateSpace, SpaceField, SpaceValue};

/// Shared one-coordinate storage for scalar quantity kinds.
#[doc(hidden)]
#[macro_export]
macro_rules! __scalar_space {
    ($ty:ty, $scalar:ty) => {
        impl $crate::QuantitySpace for $ty {
            type Scalar = $scalar;
            type Array<T: Copy> = [T; 1];
            const DIMENSION: usize = 1;

            fn splat<T: Copy>(value: T) -> Self::Array<T> {
                [value]
            }
            fn into_coordinates(self) -> Self::Array<Self::Scalar> {
                [$crate::Coordinate::into_si(self)]
            }
            fn from_coordinates(values: Self::Array<Self::Scalar>) -> Self {
                $crate::Coordinate::from_si(values[0])
            }
        }
    };
}

/// The shared relationship between a value and its rate per SI second.
/// For linear spaces, implementations must preserve the coordinate count and
/// order; one second must map rate coordinates to change coordinates unchanged.
pub trait TimeDerivative {
    /// Time rate type corresponding to one unit of `Self` per SI second.
    type Rate;

    /// Duration type paired with [`Self::Rate`] in this precision.
    type Time;
}
