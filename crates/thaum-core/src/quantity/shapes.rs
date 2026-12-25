//! Precision-specific constructors and shape arithmetic for parametric quantities.

use core::ops::Mul;

use crate::quantity::{CrossKind, DotKind, LinearKind, Quantity};
use crate::{
    Accumulator, Complex, CrossProduct, DotProduct, Matrix, Number, RealScalar, Unit, UnitSpec,
    Vector,
};

impl<K: LinearKind, R: Copy> crate::VectorFactor for Quantity<K, R> {}
impl<K: LinearKind, R: Copy> broomstick_complex::ComplexFactor for Quantity<K, R> {}

// Left-scaling of Complex, Vector, and Matrix by any Quantity<K, R>.
impl<K, R, Q> Mul<Complex<Q>> for Quantity<K, R>
where
    Quantity<K, R>: Copy + Mul<Q>,
{
    type Output = Complex<<Quantity<K, R> as Mul<Q>>::Output>;

    #[inline]
    fn mul(self, rhs: Complex<Q>) -> Self::Output {
        rhs.map(|q| self * q)
    }
}

impl<K, R, Q, const ROWS: usize, const COLS: usize> Mul<Matrix<Q, ROWS, COLS>> for Quantity<K, R>
where
    Quantity<K, R>: Copy + Mul<Q>,
{
    type Output = Matrix<<Quantity<K, R> as Mul<Q>>::Output, ROWS, COLS>;

    #[inline]
    fn mul(self, rhs: Matrix<Q, ROWS, COLS>) -> Self::Output {
        rhs.map(|q| self * q)
    }
}

impl<K, R, Q, const N: usize, F> Mul<Vector<Q, N, F>> for Quantity<K, R>
where
    Quantity<K, R>: Copy + Mul<Q>,
{
    type Output = Vector<<Quantity<K, R> as Mul<Q>>::Output, N, F>;

    #[inline]
    fn mul(self, rhs: Vector<Q, N, F>) -> Self::Output {
        rhs.map(|q| self * q)
    }
}

// Array-times-quantity and array-times-unit constructors.
impl<K, R, const N: usize> Mul<Quantity<K, R>> for [Number<R>; N]
where
    Quantity<K, R>: Copy,
    Number<R>: Mul<Quantity<K, R>, Output = Quantity<K, R>>,
{
    type Output = Vector<Quantity<K, R>, N>;

    #[inline]
    fn mul(self, rhs: Quantity<K, R>) -> Self::Output {
        Vector::from_array(self.map(|v| v * rhs))
    }
}

impl<K, R, const ROWS: usize, const COLS: usize> Mul<Quantity<K, R>> for [[Number<R>; COLS]; ROWS]
where
    Quantity<K, R>: Copy,
    Number<R>: Mul<Quantity<K, R>, Output = Quantity<K, R>>,
{
    type Output = Matrix<Quantity<K, R>, ROWS, COLS>;

    #[inline]
    fn mul(self, rhs: Quantity<K, R>) -> Self::Output {
        Matrix::from_array(self.map(|row| row.map(|v| v * rhs)))
    }
}

impl<K, P, R, S: UnitSpec, const N: usize> Mul<Unit<Quantity<K, P>, S>> for [Number<R>; N]
where
    Number<R>: Mul<Unit<Quantity<K, P>, S>, Output = Quantity<K, R>>,
{
    type Output = Vector<Quantity<K, R>, N>;

    #[inline]
    fn mul(self, rhs: Unit<Quantity<K, P>, S>) -> Self::Output {
        Vector::from_array(self.map(|v| v * rhs))
    }
}

impl<K, P, R, S: UnitSpec, const ROWS: usize, const COLS: usize> Mul<Unit<Quantity<K, P>, S>>
    for [[Number<R>; COLS]; ROWS]
where
    Number<R>: Mul<Unit<Quantity<K, P>, S>, Output = Quantity<K, R>>,
{
    type Output = Matrix<Quantity<K, R>, ROWS, COLS>;

    #[inline]
    fn mul(self, rhs: Unit<Quantity<K, P>, S>) -> Self::Output {
        Matrix::from_array(self.map(|row| row.map(|v| v * rhs)))
    }
}

// Geometric products (DotProduct and CrossProduct) driven by DotKind / CrossKind.
impl<A, B, F> DotProduct<Quantity<B, F>> for Quantity<A, F>
where
    A: LinearKind + DotKind<B>,
    B: LinearKind,
    F: RealScalar,
{
    type Output = Quantity<A::Output, F>;

    fn accumulate(self, rhs: Quantity<B, F>, sum: &mut Accumulator<f64>) {
        sum.add_product(self.0.to_f64(), rhs.0.to_f64());
    }

    fn accumulate_extended(
        self,
        rhs: Quantity<B, F>,
        sum: &mut broomstick_sum::ProductAccumulator<f64>,
    ) {
        sum.add_product(self.0.to_f64(), rhs.0.to_f64());
    }

    #[inline]
    fn dot_component(self, rhs: Quantity<B, F>) -> Self::Output {
        Quantity::from_repr(self.0 * rhs.0)
    }
}

impl<A, B, F> CrossProduct<Quantity<B, F>> for Quantity<A, F>
where
    A: LinearKind + CrossKind<B>,
    B: LinearKind,
    F: RealScalar,
{
    type Output = Quantity<A::Output, F>;

    #[inline]
    fn cross_component(self, rhs: Quantity<B, F>) -> Self::Output {
        Quantity::from_repr(self.0 * rhs.0)
    }
}

macro_rules! impl_scalar_shapes {
    ($scalar:ty) => {
        impl<K, const N: usize> Mul<Quantity<K, $scalar>> for [$scalar; N] {
            type Output = Vector<Quantity<K, $scalar>, N>;

            #[inline]
            fn mul(self, rhs: Quantity<K, $scalar>) -> Self::Output {
                Vector::from_array(self.map(|v| v * rhs))
            }
        }

        impl<K, S: UnitSpec, const N: usize> Mul<Unit<Quantity<K, $scalar>, S>> for [$scalar; N] {
            type Output = Vector<Quantity<K, $scalar>, N>;

            #[inline]
            fn mul(self, rhs: Unit<Quantity<K, $scalar>, S>) -> Self::Output {
                Vector::from_array(self.map(|v| v * rhs))
            }
        }

        impl<K, const ROWS: usize, const COLS: usize> Mul<Quantity<K, $scalar>>
            for [[$scalar; COLS]; ROWS]
        {
            type Output = Matrix<Quantity<K, $scalar>, ROWS, COLS>;

            #[inline]
            fn mul(self, rhs: Quantity<K, $scalar>) -> Self::Output {
                Matrix::from_array(self.map(|row| row.map(|v| v * rhs)))
            }
        }

        impl<K, S: UnitSpec, const ROWS: usize, const COLS: usize>
            Mul<Unit<Quantity<K, $scalar>, S>> for [[$scalar; COLS]; ROWS]
        {
            type Output = Matrix<Quantity<K, $scalar>, ROWS, COLS>;

            #[inline]
            fn mul(self, rhs: Unit<Quantity<K, $scalar>, S>) -> Self::Output {
                Matrix::from_array(self.map(|row| row.map(|v| v * rhs)))
            }
        }

        impl<K: LinearKind> DotProduct<Quantity<K, $scalar>> for $scalar {
            type Output = Quantity<K, $scalar>;

            fn accumulate(self, rhs: Quantity<K, $scalar>, sum: &mut Accumulator<f64>) {
                sum.add_product(self.to_f64(), rhs.0.to_f64());
            }

            fn accumulate_extended(
                self,
                rhs: Quantity<K, $scalar>,
                sum: &mut broomstick_sum::ProductAccumulator<f64>,
            ) {
                sum.add_product(self.to_f64(), rhs.0.to_f64());
            }

            #[inline]
            fn dot_component(self, rhs: Quantity<K, $scalar>) -> Self::Output {
                Quantity::from_repr(self * rhs.0)
            }
        }

        impl<K: LinearKind> DotProduct<$scalar> for Quantity<K, $scalar> {
            type Output = Quantity<K, $scalar>;

            fn accumulate(self, rhs: $scalar, sum: &mut Accumulator<f64>) {
                sum.add_product(self.0.to_f64(), rhs.to_f64());
            }

            fn accumulate_extended(
                self,
                rhs: $scalar,
                sum: &mut broomstick_sum::ProductAccumulator<f64>,
            ) {
                sum.add_product(self.0.to_f64(), rhs.to_f64());
            }

            #[inline]
            fn dot_component(self, rhs: $scalar) -> Self::Output {
                Quantity::from_repr(self.0 * rhs)
            }
        }

        impl<K: LinearKind> CrossProduct<Quantity<K, $scalar>> for $scalar {
            type Output = Quantity<K, $scalar>;

            #[inline]
            fn cross_component(self, rhs: Quantity<K, $scalar>) -> Self::Output {
                Quantity::from_repr(self * rhs.0)
            }
        }

        impl<K: LinearKind> CrossProduct<$scalar> for Quantity<K, $scalar> {
            type Output = Quantity<K, $scalar>;

            #[inline]
            fn cross_component(self, rhs: $scalar) -> Self::Output {
                Quantity::from_repr(self.0 * rhs)
            }
        }
    };
}

impl_scalar_shapes!(f32);
impl_scalar_shapes!(f64);

macro_rules! left_complex_scaling {
    ($scalar:ty) => {
        impl<Q> core::ops::Mul<crate::Complex<Q>> for $scalar
        where
            $scalar: core::ops::Mul<Q>,
        {
            type Output = crate::Complex<<$scalar as core::ops::Mul<Q>>::Output>;

            fn mul(self, rhs: crate::Complex<Q>) -> Self::Output {
                rhs.map(|q| self * q)
            }
        }
    };
}

macro_rules! left_shape_scaling {
    ($scalar:ty) => {
        impl<Q, const R: usize, const C: usize> core::ops::Mul<crate::Matrix<Q, R, C>> for $scalar
        where
            $scalar: core::ops::Mul<Q>,
        {
            type Output = crate::Matrix<<$scalar as core::ops::Mul<Q>>::Output, R, C>;

            fn mul(self, rhs: crate::Matrix<Q, R, C>) -> Self::Output {
                rhs.map(|q| self * q)
            }
        }

        impl<Q, const N: usize, F> core::ops::Mul<crate::Vector<Q, N, F>> for $scalar
        where
            $scalar: core::ops::Mul<Q>,
        {
            type Output = crate::Vector<<$scalar as core::ops::Mul<Q>>::Output, N, F>;

            fn mul(self, rhs: crate::Vector<Q, N, F>) -> Self::Output {
                rhs.map(|q| self * q)
            }
        }
    };
}

macro_rules! shape_constructors {
    ($component:ty) => {
        impl ComplexConstructor<$component> for crate::Complex<$component> {
            fn new(re: $component, im: $component) -> Self {
                Self::from_cartesian(re, im)
            }
        }

        impl Vector2Constructor<$component> for crate::Vector<$component, 2> {
            fn new(x: $component, y: $component) -> Self {
                Self::from_array([x, y])
            }
        }

        impl Vector3Constructor<$component> for crate::Vector<$component, 3> {
            fn new(x: $component, y: $component, z: $component) -> Self {
                Self::from_array([x, y, z])
            }
        }
    };
}

macro_rules! diagonal_constructor {
    ($component:ty) => {
        impl<const N: usize> MatrixDiagonal<$component, N> for crate::Matrix<$component, N, N> {
            fn diagonal(values: [$component; N]) -> Self {
                Self::from_array(core::array::from_fn(|r| {
                    core::array::from_fn(|c| {
                        if r == c {
                            values[r]
                        } else {
                            <$component as crate::Coordinate>::from_si(
                                <<$component as crate::Coordinate>::Scalar as crate::Zero>::zero(),
                            )
                        }
                    })
                }))
            }
        }
    };
}

macro_rules! shape_namespace {
    ($scalar:ty) => {
        pub use crate::ComplexExt;
        /// Complex value defaulting to this namespace's scalar precision.
        pub type Complex<Q = $scalar> = crate::Complex<Q>;
        /// Constructs a complex value using this namespace's precision.
        pub trait ComplexConstructor<Q>: Sized {
            /// Create a complex value from real (`re`) and imaginary (`im`) parts.
            fn new(re: Q, im: Q) -> Self;
        }

        pub use crate::{Frame, Unframed};
        /// Complex electrical impedance (`Complex<Resistance>`).
        pub type Impedance = crate::Complex<Resistance>;
        pub use crate::Matrix;
        pub use crate::Vector;
        /// Two-component vector defaulting to this namespace's scalar precision.
        pub type Vector2<Q = $scalar, F = crate::Unframed> = crate::Vector<Q, 2, F>;
        /// Three-component vector defaulting to this namespace's scalar precision.
        pub type Vector3<Q = $scalar, F = crate::Unframed> = crate::Vector<Q, 3, F>;
        /// 2×2 matrix defaulting to this namespace's scalar precision.
        pub type Matrix2<Q = $scalar> = crate::Matrix<Q, 2, 2>;
        /// 3×3 matrix defaulting to this namespace's scalar precision.
        pub type Matrix3<Q = $scalar> = crate::Matrix<Q, 3, 3>;

        /// Constructs a two-component vector using this namespace's precision.
        pub trait Vector2Constructor<Q>: Sized {
            /// Create a 2D vector from `(x, y)` components.
            fn new(x: Q, y: Q) -> Self;
        }

        /// Constructs a three-component vector using this namespace's precision.
        pub trait Vector3Constructor<Q>: Sized {
            /// Create a 3D vector from `(x, y, z)` components.
            fn new(x: Q, y: Q, z: Q) -> Self;
        }

        /// Constructs a diagonal matrix using this namespace's precision.
        pub trait MatrixDiagonal<Q, const N: usize>: Sized {
            /// Create an `N×N` diagonal matrix with `values` on the main diagonal and zeros elsewhere.
            fn diagonal(values: [Q; N]) -> Self;
        }

        // Generic impls over all LinearKind replace 136 per-kind expansions.
        impl<K: crate::LinearKind> ComplexConstructor<crate::Quantity<K, $scalar>>
            for crate::Complex<crate::Quantity<K, $scalar>>
        {
            fn new(re: crate::Quantity<K, $scalar>, im: crate::Quantity<K, $scalar>) -> Self {
                Self::from_cartesian(re, im)
            }
        }

        impl<K: crate::LinearKind> Vector2Constructor<crate::Quantity<K, $scalar>>
            for crate::Vector<crate::Quantity<K, $scalar>, 2>
        {
            fn new(x: crate::Quantity<K, $scalar>, y: crate::Quantity<K, $scalar>) -> Self {
                Self::from_array([x, y])
            }
        }

        impl<K: crate::LinearKind> Vector3Constructor<crate::Quantity<K, $scalar>>
            for crate::Vector<crate::Quantity<K, $scalar>, 3>
        {
            fn new(
                x: crate::Quantity<K, $scalar>,
                y: crate::Quantity<K, $scalar>,
                z: crate::Quantity<K, $scalar>,
            ) -> Self {
                Self::from_array([x, y, z])
            }
        }

        impl<K: crate::LinearKind, const N: usize> MatrixDiagonal<crate::Quantity<K, $scalar>, N>
            for crate::Matrix<crate::Quantity<K, $scalar>, N, N>
        {
            fn diagonal(values: [crate::Quantity<K, $scalar>; N]) -> Self {
                Self::from_array(core::array::from_fn(|r| {
                    core::array::from_fn(|c| {
                        if r == c {
                            values[r]
                        } else {
                            crate::Quantity::ZERO
                        }
                    })
                }))
            }
        }

        // Vector constructors for affine Temperature points (Complex<Temperature> is intentionally absent).
        impl Vector2Constructor<Temperature> for crate::Vector<Temperature, 2> {
            fn new(x: Temperature, y: Temperature) -> Self {
                Self::from_array([x, y])
            }
        }

        impl Vector3Constructor<Temperature> for crate::Vector<Temperature, 3> {
            fn new(x: Temperature, y: Temperature, z: Temperature) -> Self {
                Self::from_array([x, y, z])
            }
        }

        crate::quantity::shape_constructors!(Number);
        crate::quantity::diagonal_constructor!(Number);
        crate::quantity::left_complex_scaling!(Number);
        crate::quantity::left_shape_scaling!(Number);
        crate::quantity::shape_constructors!($scalar);
        crate::quantity::diagonal_constructor!($scalar);

        /// Constructs a dimensionless identity using this namespace's precision.
        pub trait MatrixIdentity: Sized {
            /// Create the multiplicative identity matrix.
            fn identity() -> Self;
        }

        impl<const N: usize> MatrixIdentity for crate::Matrix<$scalar, N, N> {
            fn identity() -> Self {
                Self::from_array(core::array::from_fn(|r| {
                    core::array::from_fn(|c| if r == c { 1.0 } else { 0.0 })
                }))
            }
        }

        crate::quantity::left_shape_scaling!($scalar);
    };
}

pub(crate) use {
    diagonal_constructor, left_complex_scaling, left_shape_scaling, shape_constructors,
    shape_namespace,
};
