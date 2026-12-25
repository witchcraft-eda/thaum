//! Tolerance comparisons for owned runtime vectors and matrices.
use crate::{DynamicMatrix, DynamicVector};
use thaum::{Coordinate, RealScalar, ToleranceValue};

macro_rules! owner_tolerance {
    ($name:ident) => {
        impl<Q: Coordinate, B: core::ops::Deref> ToleranceValue<Q> for &$name<Q, B>
        where
            Q::Scalar: RealScalar,
            B::Target: AsRef<[Q]>,
        {
            fn tolerance_error(self, expected: Self, absolute: Q, relative: Q::Scalar) -> f64 {
                self.view()
                    .tolerance_error(expected.view(), absolute, relative)
            }
        }
    };
}

owner_tolerance!(DynamicVector);
owner_tolerance!(DynamicMatrix);
