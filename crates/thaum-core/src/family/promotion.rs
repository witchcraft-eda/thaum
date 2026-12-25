//! Family selection and complete-representation conversion. Promotion preserves
//! differentiated operands; ordinary operands retain the receiver's precision.
use super::{
    ConstantRepresentation, FamilyRepresentation, FamilyTypes, RepresentationValue, f32, f64,
};

/// Select a common family with conversions from both operands.
#[doc(hidden)]
pub trait Merge<Rhs: FamilyRepresentation>: FamilyRepresentation {
    type Output: FamilyTypes + LiftFrom<Self> + LiftFrom<Rhs>;
}

#[doc(hidden)]
pub type Common<L, R> = <L as Merge<R>>::Output;

/// Convert a complete representation. Derivative demotion and implicit conversion
/// between differentiated precisions are deliberately not implemented.
#[doc(hidden)]
pub trait LiftFrom<Source: FamilyRepresentation>: FamilyRepresentation {
    fn lift_representation(value: Source::Representation) -> Self::Representation;
}

impl<Q: FamilyTypes> Merge<f32::Values> for Q {
    type Output = Q;
}

impl<Q: FamilyTypes> Merge<f64::Values> for Q {
    type Output = Q;
}

impl<Q: FamilyTypes> LiftFrom<f32::Values> for Q {
    fn lift_representation(value: core::primitive::f32) -> Self::Representation {
        Self::Representation::constant_from_si(value.into())
    }
}

impl<Q: FamilyTypes> LiftFrom<f64::Values> for Q {
    fn lift_representation(value: core::primitive::f64) -> Self::Representation {
        Self::Representation::constant_from_si(value)
    }
}

#[cfg(feature = "autodiff")]
macro_rules! differentiated {
    ($p:ident) => {
        impl Merge<$p::Perturbations> for $p::Perturbations {
            type Output = Self;
        }

        impl LiftFrom<$p::Perturbations> for $p::Perturbations {
            fn lift_representation(value: Self::Representation) -> Self::Representation {
                value
            }
        }

        impl Merge<$p::Perturbations> for f32::Values {
            type Output = $p::Perturbations;
        }

        impl Merge<$p::Perturbations> for f64::Values {
            type Output = $p::Perturbations;
        }
    };
}

#[cfg(feature = "autodiff")]
differentiated!(f32);
#[cfg(feature = "autodiff")]
differentiated!(f64);

/// Nominal physical kind, independent of numeric representation and geometry.
#[doc(hidden)]
pub trait QuantityKind: Sized {
    type Value<Q: FamilyTypes>: FamilyScalar<Kind = Self, Family = Q>;
}

/// Rebind the physical kind while retaining the entire numeric representation.
#[doc(hidden)]
pub trait FamilyScalar: RepresentationValue {
    type Family: FamilyTypes;
    type Kind: QuantityKind;
    fn into_representation(self) -> <Self::Family as FamilyRepresentation>::Representation;
    fn from_representation(value: <Self::Family as FamilyRepresentation>::Representation) -> Self;
}

#[doc(hidden)]
pub type Repr<V, Q> = <<V as FamilyScalar>::Kind as QuantityKind>::Value<Q>;

/// Promote a scalar into another family while keeping its quantity kind.
pub fn lift<V: FamilyScalar, Q: FamilyTypes + LiftFrom<V::Family>>(value: V) -> Repr<V, Q> {
    Repr::<V, Q>::from_representation(<Q as LiftFrom<V::Family>>::lift_representation(
        value.into_representation(),
    ))
}

macro_rules! directions {
    ($p:ident) => {
        impl FamilyScalar for core::primitive::$p {
            type Family = $p::Values;
            type Kind = super::kinds::Direction;

            fn into_representation(self) -> Self {
                self
            }
            fn from_representation(value: Self) -> Self {
                value
            }
        }

        #[cfg(feature = "autodiff")]
        impl FamilyScalar
            for crate::differentiation::Dual<core::primitive::$p, core::primitive::$p>
        {
            type Family = $p::Perturbations;
            type Kind = super::kinds::Direction;

            fn into_representation(self) -> Self {
                self
            }
            fn from_representation(value: Self) -> Self {
                value
            }
        }
    };
}

directions!(f32);
directions!(f64);
