//! Coherent ordinary and differentiable representations of physical quantities.
//! Models use one `QuantityFamily` across geometry and chemistry.
//! Use `.erase()` on the unit expression so the same operator bound works
//! for every scale of a given kind.
//!
//! ```
//! # extern crate thaum_core as thaum;
//! use thaum::prelude::*;
//! use thaum::f64::{Length, centimeter, meter};
//! quantity_space! { struct Position { x: Length } }
//! fn model<Q: QuantityFamily>(s: Position<Q>) -> Q::Length {
//!     let x = s.x / meter.erase();
//!     centimeter.erase() * (1.0 + x * x)
//! }
//! let state: Position<thaum::family::f32::Values> = Position {
//!     x: 2.0 * thaum::f32::meter,
//! };
//! let value = model(state);
//! assert_eq!(value.in_unit(thaum::f32::centimeter), 5.0_f32);
//! ```
//!
//! Units preserve nominal kinds. A force-length product can have more than
//! one meaning, so the caller must choose.
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::prelude::*;
//! use thaum::f64::*;
//! quantity_space! { struct Input { force: Force } }
//! fn wrong<Q: QuantityFamily>(s: Input<Q>) -> Q::Energy { s.force * meter.erase() }
//! ```

use crate::{Coordinate, RealScalar};

use crate::differentiation;
#[cfg(feature = "autodiff")]
use crate::differentiation::Dual;

mod promotion;
mod representation;
mod shapes;
pub use promotion::lift;
#[doc(hidden)]
pub use promotion::{Common, FamilyScalar, LiftFrom, Merge, QuantityKind, Repr};
#[doc(hidden)]
pub use representation::{RealArithmetic, RepresentationValue, WorkingRepresentation};

/// Complete numeric storage for a family, independent of its physical kinds.
#[doc(hidden)]
pub trait FamilyRepresentation: Sized {
    type Representation: WorkingRepresentation + crate::Accumulable<Total = Self::Representation>;
}

#[doc(hidden)]
pub use crate::number::ConstantRepresentation;

#[cfg(feature = "autodiff")]
impl<V: Coordinate, D: Coordinate<Scalar = V::Scalar>> ConstantRepresentation for Dual<V, D>
where
    V::Scalar: RealScalar,
{
    fn constant_from_si(value: f64) -> Self {
        Self::new(
            V::from_si(V::Scalar::from_f64(value)),
            D::from_si(V::Scalar::from_f64(0.0)),
        )
    }
}

/// Common arithmetic retained in both ordinary and differentiable families.
pub trait FamilyValue<N>:
    ConstantRepresentation
    + crate::Zero
    + crate::Accumulable<Total = Self>
    + core::iter::Sum
    + for<'a> core::iter::Sum<&'a Self>
    + RepresentationValue
    + crate::VectorFactor
    + PartialOrd
    + differentiation::CheckedBranch
    + core::ops::Sub<Output = Self>
    + core::ops::Neg<Output = Self>
    + core::ops::Mul<N, Output = Self>
    + core::ops::Div<N, Output = Self>
    + core::ops::Div<Self, Output = N>
{
}

impl<T, N> FamilyValue<N> for T where
    T: ConstantRepresentation
        + crate::Zero
        + crate::Accumulable<Total = T>
        + core::iter::Sum
        + for<'a> core::iter::Sum<&'a T>
        + RepresentationValue
        + crate::VectorFactor
        + PartialOrd
        + differentiation::CheckedBranch
        + core::ops::Sub<Output = T>
        + core::ops::Neg<Output = T>
        + core::ops::Mul<N, Output = T>
        + core::ops::Div<N, Output = T>
        + core::ops::Div<T, Output = N>
{
}

/// Maps a concrete parameter to the same physical kind in a selected family.
///
/// ```compile_fail
/// # extern crate thaum_core as thaum;
/// use thaum::{QuantityFamily, f64::*};
/// fn wrong<Q: QuantityFamily>() -> Q::Length { Q::constant(2.0 * radian) }
/// ```
pub trait FamilyConstant<Q: QuantityFamily> {
    /// Corresponding representation of this parameter within family `Q`.
    type Output;

    /// Lift this concrete value into family `Q` as a constant.
    fn lift(self) -> Self::Output;
}

include!(concat!(env!("OUT_DIR"), "/quantity_family.rs"));

/// Ordinary representation selected by an imported quantity or field type.
pub trait OrdinaryFamily {
    /// Ordinary [`QuantityFamily`] associated with this type's numeric precision.
    type Family;
}

impl<Q: QuantityFamily, V: FamilyConstant<Q>, const N: usize, F> FamilyConstant<Q>
    for crate::Vector<V, N, F>
{
    type Output = crate::Vector<V::Output, N, F>;
    fn lift(self) -> Self::Output {
        self.map(Q::constant)
    }
}

impl<V: OrdinaryFamily, const N: usize, F> OrdinaryFamily for crate::Vector<V, N, F> {
    type Family = V::Family;
}
