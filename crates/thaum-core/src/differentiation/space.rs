//! Named model-state declaration macro. Generates the generic state, its named
//! rate view, and differentiation plumbing; it never provides a physical model.

/// Declare a nonempty family-generic linear record with optional named time rates.
/// Imported field types select the default ordinary precision. Scalar quantities,
/// their aliases, homogeneous vectors, and nested declarations are supported;
/// matrix and affine-point fields are not. All imported fields must agree in
/// precision. Use `Name<family::f32::Values>` or `Name<family::f64::Values>` to
/// override the default explicitly.
///
/// `struct Name { ... }` omits the named rate; `TimeDerivative::Rate` then uses
/// `PerSecond<Name<Q>>`. `struct Name => Rate { ... }` also generates `Rate<Q>`.
/// Both forms can be parameter records lifted in one call with `Q::constant`.
/// The macro shares coordinate layout and ordinary arithmetic with the concrete
/// `QuantitySpace` derive. It additionally supplies family representations and supports automatic
/// differentiation when the `autodiff` feature is enabled.
///
/// A named rate can be integrated over a duration and added to the state.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::{quantity_space, f64::*};
/// quantity_space! { struct Position => Motion { x: Length } }
/// let state: Position = Position { x: 2.0 * meter };
/// let rates: Motion = Motion { x: 3.0 * meter / second };
/// let next = state + rates * (2.0 * second);
/// assert_eq!(next.x, 8.0 * meter);
/// ```
///
/// Imported fields cannot silently mix precision.
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::quantity_space;
/// quantity_space! {
///     struct Mixed { x: thaum::f32::Length, y: thaum::f64::Length }
/// }
/// ```
#[macro_export]
macro_rules! quantity_space {
    ($($body:tt)*) => {
        $crate::__quantity_space! { $crate; $($body)* }
    };
}

/// Declare a family-generic physical state with linear and affine (`Temperature`) fields.
///
/// Generates `Name<Q>`, its linear increment record (`NameIncrement<Q>` or custom), and its
/// time-rate record (`NameRate<Q>` or custom), implementing [`crate::StateSpace`],
/// [`crate::AffineState`], [`crate::QuantitySpace`] on the increment/rate, and
/// [`crate::differentiation::DifferentiableState`] when `autodiff` is enabled.
///
/// Forms:
/// - `struct Name { ... }` (generates `NameIncrement`, `NameRate`)
/// - `struct Name => Rate { ... }` (generates `NameIncrement`, `Rate`)
/// - `struct Name => (Increment, Rate) { ... }` or `struct Name => Increment, Rate { ... }`
#[macro_export]
macro_rules! state_space {
    ($($body:tt)*) => {
        $crate::__state_space! { $crate; $($body)* }
    };
}

// Resolve this feature in `thaum` itself. A consuming crate may rename `thaum`
// or have the feature enabled transitively through `thaum-autodiff`.
#[doc(hidden)]
#[cfg(feature = "autodiff")]
#[macro_export]
macro_rules! __if_autodiff {
    ($($items:item)*) => { $($items)* };
}

#[doc(hidden)]
#[cfg(not(feature = "autodiff"))]
#[macro_export]
macro_rules! __if_autodiff {
    ($($tokens:tt)*) => {};
}
