//! Owned container iteration built on `gemmstone_core` iterators.
use super::{DynamicIter, DynamicIterMut, DynamicMatrix, DynamicVector};

macro_rules! borrowed_iteration {
    ($name:ident, $into:ident) => {
        impl<'a, Q, B: core::ops::Deref> IntoIterator for &'a $name<Q, B>
        where
            B::Target: AsRef<[Q]>,
        {
            type Item = &'a Q;
            type IntoIter = DynamicIter<'a, Q>;

            fn into_iter(self) -> Self::IntoIter {
                self.view().iter()
            }
        }

        impl<'a, Q> IntoIterator for &'a mut $name<Q> {
            type Item = &'a mut Q;
            type IntoIter = DynamicIterMut<'a, Q>;

            fn into_iter(self) -> Self::IntoIter {
                self.view_mut().into_iter()
            }
        }

        impl<Q> IntoIterator for $name<Q> {
            type Item = Q;
            type IntoIter = alloc::vec::IntoIter<Q>;

            fn into_iter(self) -> Self::IntoIter {
                self.$into().into_iter()
            }
        }
    };
}

borrowed_iteration!(DynamicMatrix, into_logical_vec);
borrowed_iteration!(DynamicVector, into_vec);
