//! Geometry adapters use the general family conversion and working-precision
//! contracts; quantity kinds and promotions do not depend on geometry.
use super::representation::check_vector;
use thaum::{
    RotationError, Vector,
    family::{
        FamilyRepresentation, FamilyScalar, FamilyTypes, LiftFrom, QuantityKind, Repr,
        WorkingRepresentation, lift,
    },
};

#[doc(hidden)]
pub trait DimensionlessKind: QuantityKind {}
impl DimensionlessKind for thaum::family::kinds::Number {}
impl DimensionlessKind for thaum::family::kinds::Direction {}

pub(super) fn number<N: FamilyScalar, Q: FamilyTypes + LiftFrom<N::Family>>(value: N) -> Q::Number
where
    N::Kind: DimensionlessKind,
{
    Q::Number::from_representation(<Q as LiftFrom<N::Family>>::lift_representation(
        value.into_representation(),
    ))
}

pub(super) fn checked_vector<V: FamilyScalar, Q: FamilyTypes + LiftFrom<V::Family>, F>(
    vector: Vector<V, 3, F>,
) -> Result<Vector<Repr<V, Q>, 3, F>, RotationError> {
    check_vector(check_vector(vector)?.map(lift::<V, Q>))
}

pub(super) type Working<Q> =
    <<Q as FamilyRepresentation>::Representation as WorkingRepresentation>::Working;

pub(super) fn working<V: FamilyScalar>(value: V) -> Working<V::Family> {
    value.into_representation().into_working()
}

pub(super) fn from_working<V: FamilyScalar>(value: Working<V::Family>) -> V {
    V::from_representation(<V::Family as FamilyRepresentation>::Representation::from_working(value))
}

pub(super) fn rotate<Q: FamilyTypes, V: FamilyScalar<Family = Q>>(
    quaternion: [Q::Number; 4],
    vector: [V; 3],
) -> Result<[V; 3], RotationError> {
    let q = crate::quaternion::normalize(quaternion.map(working), RotationError::ZeroQuaternion)?;
    Ok(crate::quaternion::rotate(q, vector.map(working)).map(from_working))
}
