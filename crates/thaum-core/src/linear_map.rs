use crate::Coordinate;
/// A map between named quantity spaces. Coefficients are checked by the builder
/// before being stored as canonical SI numbers in fixed-size arrays.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// use thaum::{QuantitySpace, linear_map};
/// #[derive(Clone, Copy, QuantitySpace)]
/// #[quantity_space(rate = Rates)]
/// struct Position { x: Length }
/// let gain = linear_map!(|s: Rates| Rates { x: 2.0 * s.x });
/// let rate = gain.solve(Rates { x: 4.0 * meter / second })?;
/// let next = Position { x: 1.0 * meter } + rate * (0.5 * second);
/// assert_eq!(next.x, 2.0 * meter);
/// # Ok::<(), thaum::SolveError>(())
/// ```
///
/// Both constructors check coefficient kinds:
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// use thaum::{QuantitySpace, linear_map};
/// #[derive(QuantitySpace)]
/// struct Motion { x: Velocity }
/// let invalid = linear_map! { Motion => Motion { x: { x: 1.0 * meter } } };
/// ```
///
/// Equation inputs must occur linearly, even when a nonlinear expression would
/// have a compatible Rust type:
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{QuantitySpace, linear_map};
/// #[derive(QuantitySpace)]
/// struct Pair { x: f64, y: f64 }
/// let invalid = linear_map!(|s: Pair| Pair { x: s.x * s.y, y: s.y });
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{QuantitySpace, linear_map};
/// #[derive(QuantitySpace)]
/// struct Pair { x: f64, y: f64 }
/// let invalid = linear_map!(|s: Pair| Pair { x: s.x / s.y, y: s.y });
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{QuantitySpace, linear_map};
/// #[derive(QuantitySpace)]
/// struct Pair { x: f64, y: f64 }
/// let invalid = linear_map!(|s: Pair| Pair { x: s.x.sin(), y: s.y });
/// ```
///
/// Constant forcing stays outside the linear map:
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{QuantitySpace, linear_map};
/// #[derive(QuantitySpace)]
/// struct Pair { x: f64, y: f64 }
/// let invalid = linear_map!(|s: Pair| Pair { x: s.x + 1.0, y: s.y });
/// ```
///
/// Unknown and duplicate selectors are rejected:
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{QuantitySpace, linear_map};
/// #[derive(QuantitySpace)]
/// struct Pair { x: f64, y: f64 }
/// let invalid = linear_map! { Pair => Pair { x: { unknown: 1.0 } } };
/// ```
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{QuantitySpace, linear_map};
/// #[derive(QuantitySpace)]
/// struct Pair { x: f64, y: f64 }
/// let invalid = linear_map! { Pair => Pair { x: { x: 1.0, x: 2.0 } } };
/// ```
pub type LinearMap<A, B> = thaum_model::LinearMap<A, B, SiRates>;
/// Wrong coefficient kinds fail to compile:
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// use thaum::{LinearMap, QuantitySpace};
/// #[derive(QuantitySpace)]
/// struct D { x: Vector2<Length> }
/// #[derive(QuantitySpace)]
/// struct F { f: Vector2<Force> }
/// let wrong = Matrix2::from_array([[1.0 * meter; 2]; 2]);
/// let _ = LinearMap::<D, F>::builder().block(F::f, D::x, wrong).build();
/// ```
///
/// Incompatible fixed shapes fail to compile:
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::f64::*;
/// use thaum::{LinearMap, QuantitySpace};
/// #[derive(QuantitySpace)]
/// struct D { x: Vector3<Length> }
/// #[derive(QuantitySpace)]
/// struct F { f: Vector2<Force> }
/// let wrong_shape = Matrix3::from_array([[1.0 * newton / meter; 3]; 3]);
/// let _ = LinearMap::<D, F>::builder().block(F::f, D::x, wrong_shape).build();
/// ```
pub type LinearMapBuilder<A, B> = thaum_model::LinearMapBuilder<A, B, SiRates>;

/// SI rates for all physical quantities and dimensionless scalars.
#[doc(hidden)]
pub struct SiRates;
impl<T: crate::TimeDerivative> thaum_model::linear_map::RateOf<T> for SiRates {
    type Rate = T::Rate;
}
pub use thaum_model::{FieldComponents, LinearMapFactorization, MapCoefficient};
impl<Q: Coordinate, const N: usize, F> FieldComponents<Q, N> for crate::Vector<Q, N, F> {}
