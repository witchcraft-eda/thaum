//! Numeric hooks shared by families and their consumers. Reading a primal is
//! reserved for numerical scaling and branch selection, never for promotion.
use crate::{Coordinate, NumberRepresentation, RealScalar};
#[cfg(feature = "autodiff")]
use crate::{Number, differentiation::Dual};
#[cfg(feature = "autodiff")]
use broomstick_core::{Arithmetic, Magnitude};
use broomstick_core::{Elementary, Float};

#[doc(hidden)]
pub trait RepresentationValue: Copy {
    fn primal_si(self) -> f64;
    fn finite(self) -> bool;
}

impl<V: Coordinate> RepresentationValue for V
where
    V::Scalar: RealScalar,
{
    fn primal_si(self) -> f64 {
        self.into_si().to_f64()
    }
    fn finite(self) -> bool {
        self.primal_si().is_finite()
    }
}

#[cfg(feature = "autodiff")]
impl<V: Coordinate, D: Coordinate<Scalar = V::Scalar>> RepresentationValue for Dual<V, D>
where
    V::Scalar: RealScalar,
{
    fn primal_si(self) -> f64 {
        self.value.into_si().to_f64()
    }
    fn finite(self) -> bool {
        self.primal_si().is_finite() && self.tangent.into_si().to_f64().is_finite()
    }
}

#[cfg(feature = "autodiff")]
impl<S: RealScalar> RepresentationValue for Number<Dual<S, S>> {
    fn primal_si(self) -> f64 {
        self.into_inner().value.to_f64()
    }
    fn finite(self) -> bool {
        let d = self.into_inner();
        d.value.to_f64().is_finite() && d.tangent.to_f64().is_finite()
    }
}

/// Smooth scalar primitives for numerical kernels. Arguments to `sin_cos` and
/// results of `atan2` use radians; physical angle wrapping happens at the boundary.
#[doc(hidden)]
pub trait RealArithmetic: NumberRepresentation + RepresentationValue {
    fn sqrt(self) -> Self;
    fn sin_cos(self) -> (Self, Self);
    fn atan2(self, x: Self) -> Self;
    /// Divide by a nonzero norm, allowing derivatives to cancel before scaling.
    fn div_by_norm(self, norm: Self) -> Self {
        self / norm
    }
    fn norm<const N: usize>(scaled: [Self; N]) -> Self;
    /// Sum short products without restricting intermediate exponents to the
    /// output range. Values and derivatives are accumulated independently.
    fn sum_products<const TERMS: usize, const FACTORS: usize>(
        terms: [[Self; FACTORS]; TERMS],
    ) -> Self;
}

/// Explicit scratch precision for numerically sensitive kernels. Ordinary
/// f32 values work in f64; differentiated families retain their native precision
/// and complete derivative representation. Narrowing happens at the boundary.
#[doc(hidden)]
pub trait WorkingRepresentation: RealArithmetic {
    type Working: RealArithmetic;
    fn into_working(self) -> Self::Working;
    fn from_working(value: Self::Working) -> Self;
}

macro_rules! real {
    ($s:ty) => {
        impl RealArithmetic for $s {
            fn sqrt(self) -> Self {
                Elementary::sqrt(self)
            }
            fn sin_cos(self) -> (Self, Self) {
                Elementary::sin_cos(self)
            }
            fn atan2(self, x: Self) -> Self {
                Float::atan2(self, x)
            }
            fn norm<const N: usize>(scaled: [Self; N]) -> Self {
                scaled.into_iter().fold(0.0, Float::hypot)
            }

            fn sum_products<const T: usize, const F: usize>(terms: [[Self; F]; T]) -> Self {
                broomstick_sum::sum_products(terms)
            }
        }

        impl WorkingRepresentation for $s {
            type Working = f64;
            fn into_working(self) -> f64 {
                self.into()
            }
            fn from_working(value: f64) -> Self {
                value as Self
            }
        }

        #[cfg(feature = "autodiff")]
        impl RealArithmetic for Dual<$s, $s> {
            fn div_by_norm(self, norm: Self) -> Self {
                let value = self.value / norm.value;
                // The separate derivatives divided by a small norm can both
                // overflow even when the derivative of their ratio is finite.
                let tangent = Arithmetic::mul_add(-value, norm.tangent, self.tangent) / norm.value;
                Self::new(value, tangent)
            }
            fn sqrt(self) -> Self {
                let root = Elementary::sqrt(self.value);
                Self::new(root, self.tangent / (2.0 * root))
            }
            fn sin_cos(self) -> (Self, Self) {
                let (sin, cos) = Elementary::sin_cos(self.value);
                (
                    Self::new(sin, cos * self.tangent),
                    Self::new(cos, -sin * self.tangent),
                )
            }
            fn atan2(self, x: Self) -> Self {
                let scale = Magnitude::abs(x.value).max(Magnitude::abs(self.value));
                let a = x.value / scale;
                let b = self.value / scale;
                Self::new(
                    Float::atan2(self.value, x.value),
                    (a * (self.tangent / scale) - b * (x.tangent / scale)) / (a * a + b * b),
                )
            }
            fn norm<const N: usize>(scaled: [Self; N]) -> Self {
                scaled
                    .into_iter()
                    .fold(Self::new(0.0, 0.0), |s, v| s + v * v)
                    .sqrt()
            }

            fn sum_products<const T: usize, const F: usize>(terms: [[Self; F]; T]) -> Self {
                let value = broomstick_sum::sum_products(terms.map(|term| term.map(|v| v.value)));
                // Expand the product rule before evaluating products: dividing
                // by primal factors would lose zero-valued factors and tiny seeds.
                let tangent = broomstick_sum::sum_products(terms.into_iter().flat_map(|term| {
                    (0..F).filter_map(move |seed| {
                        (term[seed].tangent != 0.0).then(|| {
                            core::array::from_fn::<_, F, _>(|i| {
                                if i == seed {
                                    term[i].tangent
                                } else {
                                    term[i].value
                                }
                            })
                        })
                    })
                }));
                Self::new(value, tangent)
            }
        }

        #[cfg(feature = "autodiff")]
        impl WorkingRepresentation for Dual<$s, $s> {
            type Working = Self;
            fn into_working(self) -> Self {
                self
            }
            fn from_working(value: Self) -> Self {
                value
            }
        }
    };
}

real!(f32);
real!(f64);
