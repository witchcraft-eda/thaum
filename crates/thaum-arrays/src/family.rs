//! Shape-preserving family selection for owned runtime vectors and matrices.
use crate::{DynamicMatrix, DynamicVector};
use thaum::{
    QuantityFamily,
    family::{FamilyConstant, OrdinaryFamily},
};

impl<V: OrdinaryFamily, B> OrdinaryFamily for DynamicVector<V, B> {
    type Family = V::Family;
}

impl<V: OrdinaryFamily, B> OrdinaryFamily for DynamicMatrix<V, B> {
    type Family = V::Family;
}

impl<Q: QuantityFamily, V: FamilyConstant<Q>> FamilyConstant<Q> for DynamicVector<V> {
    type Output = DynamicVector<V::Output>;

    fn lift(self) -> Self::Output {
        self.map(Q::constant)
    }
}

impl<Q: QuantityFamily, V: FamilyConstant<Q>> FamilyConstant<Q> for DynamicMatrix<V> {
    type Output = DynamicMatrix<V::Output>;

    fn lift(self) -> Self::Output {
        self.map(Q::constant)
    }
}
