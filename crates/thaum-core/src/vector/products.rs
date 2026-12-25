use broomstick_core::{Coordinate, Float, Zero};
use broomstick_sum::{Accumulator, ProductAccumulator};

/// A registered scalar-product relationship; it can differ from scalar `Mul`.
/// Plain reductions require an additive zero. Floating coordinates are required
/// only by compensated reductions, so certified enclosures can retain their
/// own arithmetic and registered physical output kinds.
pub trait DotProduct<Rhs = Self>: Copy {
    /// Scalar or physical quantity type produced by the dot product.
    type Output: Zero;

    /// Multiply one pair of corresponding components in the dot product.
    fn dot_component(self, rhs: Rhs) -> Self::Output;

    /// Internal reduction customization over library-controlled views. Shapes
    /// must agree; mismatches panic before evaluating component products.
    #[doc(hidden)]
    // Fixed arrays use this same kernel; expose their lengths to the optimizer.
    #[inline(always)]
    fn dot(
        left: broomstick_views::VectorView<'_, Self>,
        right: broomstick_views::VectorView<'_, Rhs>,
    ) -> Self::Output
    where
        Rhs: Copy,
    {
        assert_eq!(left.len(), right.len());
        if let (Some(left), Some(right)) = (left.as_slice(), right.as_slice()) {
            return left
                .iter()
                .zip(right)
                .fold(Self::Output::zero(), |sum, (&a, &b)| {
                    sum + a.dot_component(b)
                });
        }
        left.iter()
            .zip(right.iter())
            .fold(Self::Output::zero(), |sum, (&a, &b)| {
                sum + a.dot_component(b)
            })
    }

    /// Accumulate a term in canonical SI coordinates with f64 working precision.
    /// Built-in relationships override this to recover product rounding errors.
    fn accumulate(self, rhs: Rhs, sum: &mut Accumulator<f64>)
    where
        Self: Coordinate,
        Self::Output: Coordinate<Repr = Self::Repr>,
    {
        sum.add(self.dot_component(rhs).into_scalar().to_f64());
    }

    /// Accumulate a term in extended-exponent canonical SI coordinates without
    /// intermediate product overflow or underflow.
    fn accumulate_extended(self, rhs: Rhs, sum: &mut ProductAccumulator<f64>)
    where
        Self: Coordinate,
        Self::Output: Coordinate<Repr = Self::Repr>,
    {
        sum.add_term(self.dot_component(rhs).into_scalar().to_f64());
    }
}

/// A registered cross-product relationship, such as length × force → torque.
pub trait CrossProduct<Rhs = Self>: Coordinate {
    /// Component quantity type produced by the cross product.
    type Output: Coordinate<Repr = Self::Repr>;

    /// Multiply one cross-product term `a[j] * b[k]`.
    fn cross_component(self, rhs: Rhs) -> Self::Output;
}

macro_rules! float_products {
    ($ty:ty) => {
        impl DotProduct for $ty {
            type Output = Self;
            fn dot_component(self, rhs: Self) -> Self {
                self * rhs
            }
            fn accumulate(self, rhs: Self, sum: &mut Accumulator<f64>) {
                sum.add_product(self.to_f64(), rhs.to_f64());
            }
            fn accumulate_extended(self, rhs: Self, sum: &mut ProductAccumulator<f64>) {
                sum.add_product(self.to_f64(), rhs.to_f64());
            }
        }
        impl CrossProduct for $ty {
            type Output = Self;
            fn cross_component(self, rhs: Self) -> Self {
                self * rhs
            }
        }
    };
}
float_products!(f32);
float_products!(f64);

/// Right-handed cross product for three components with a registered output kind.
pub fn cross<L: CrossProduct<R>, R: Copy>(a: [L; 3], b: [R; 3]) -> [L::Output; 3] {
    core::array::from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        Coordinate::from_scalar(
            a[j].cross_component(b[k]).into_scalar() - a[k].cross_component(b[j]).into_scalar(),
        )
    })
}
