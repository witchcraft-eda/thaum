//! Tolerance comparisons for borrowed shapes.
use crate::{
    Coordinate, MatrixView, MatrixViewMut, RealScalar, ToleranceValue, VectorView, VectorViewMut,
};

impl<Q: Coordinate> ToleranceValue<Q> for VectorView<'_, Q>
where
    Q::Scalar: RealScalar,
{
    fn tolerance_error(self, expected: Self, absolute: Q, relative: Q::Scalar) -> f64 {
        if self.len() != expected.len() {
            return f64::INFINITY;
        }

        crate::tolerance::component_tolerance_error(
            self.iter().copied().zip(expected.iter().copied()),
            absolute,
            relative,
        )
    }
}

impl<Q: Coordinate> ToleranceValue<Q> for MatrixView<'_, Q>
where
    Q::Scalar: RealScalar,
{
    fn tolerance_error(self, expected: Self, absolute: Q, relative: Q::Scalar) -> f64 {
        if self.shape() != expected.shape() {
            return f64::INFINITY;
        }

        crate::tolerance::component_tolerance_error(
            self.iter().copied().zip(expected.iter().copied()),
            absolute,
            relative,
        )
    }
}

macro_rules! borrowed_tolerance {
    ($type:ty, $view:ident) => {
        impl<Q: Coordinate> ToleranceValue<Q> for &$type
        where
            Q::Scalar: RealScalar,
        {
            fn tolerance_error(self, expected: Self, absolute: Q, relative: Q::Scalar) -> f64 {
                self.$view()
                    .tolerance_error(expected.$view(), absolute, relative)
            }
        }
    };
}

borrowed_tolerance!(VectorViewMut<'_, Q>, as_view);
borrowed_tolerance!(MatrixViewMut<'_, Q>, as_view);
