//! Family selection for borrowed vectors and matrices.
use super::OrdinaryFamily;
use crate::{MatrixView, MatrixViewMut, VectorView, VectorViewMut};

macro_rules! ordinary_family {
    ($($type:ty),* $(,)?) => {
        $(
            impl<V: OrdinaryFamily> OrdinaryFamily for $type {
                type Family = V::Family;
            }
        )*
    };
}

ordinary_family!(
    VectorView<'_, V>,
    VectorViewMut<'_, V>,
    MatrixView<'_, V>,
    MatrixViewMut<'_, V>,
);
