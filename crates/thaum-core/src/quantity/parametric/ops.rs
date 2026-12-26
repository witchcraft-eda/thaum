use core::marker::PhantomData;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use super::{
    DivKind, KindOutput, LinearKind, MulKind, Quantity, ReciprocalKind, UnitKindOutput, kinds,
};
#[cfg(feature = "autodiff")]
use crate::RealScalar;
use crate::unit::{LinearScale, UnitSpec};
use crate::{Number, One, Unit, UnitDiv, UnitMul, Zero};

// ── Backing scalar operation hooks ───────────────────────────────────────────

/// Backing scalar multiplication, allowing AD representations to use overflow recovery.
pub trait ScalarMul: Copy {
    fn scalar_mul(self, rhs: Self) -> Self;
}

/// Backing scalar division, allowing AD representations to use overflow recovery.
pub trait ScalarDiv: Copy {
    fn scalar_div(self, rhs: Self) -> Self;
}

/// Backing scalar unit scaling (exact decimal divisor preservation + AD tangent scaling).
pub trait UnitScaleScalar: Copy {
    fn scale_to_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self;
    fn scale_from_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self;
    fn unit_div<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self;
}

macro_rules! impl_prim_scalar_ops {
    ($ty:ty) => {
        impl ScalarMul for $ty {
            #[inline(always)]
            fn scalar_mul(self, rhs: Self) -> Self {
                self * rhs
            }
        }
        impl ScalarDiv for $ty {
            #[inline(always)]
            fn scalar_div(self, rhs: Self) -> Self {
                self / rhs
            }
        }
    };
}

impl_prim_scalar_ops!(f32);
impl_prim_scalar_ops!(f64);
impl_prim_scalar_ops!(i32);
impl_prim_scalar_ops!(i64);

#[inline(always)]
fn f64_unit_div<U, S: UnitSpec>(unit: &Unit<U, S>, rhs: f64) -> f64 {
    match unit.conversion() {
        LinearScale::Multiply(s) => s / rhs,
        LinearScale::Divide(d) => {
            let denom = d * rhs;
            if denom.is_infinite() && rhs.is_finite() {
                (1.0 / d) / rhs
            } else {
                1.0 / denom
            }
        }
    }
}

impl UnitScaleScalar for f64 {
    #[inline(always)]
    fn scale_to_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
        unit.scale_to_si(self)
    }
    #[inline(always)]
    fn scale_from_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
        unit.scale_from_si(self)
    }
    #[inline(always)]
    fn unit_div<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
        f64_unit_div(unit, self)
    }
}

impl UnitScaleScalar for f32 {
    #[inline(always)]
    fn scale_to_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
        unit.scale_to_si(self as f64) as f32
    }
    #[inline(always)]
    fn scale_from_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
        unit.scale_from_si(self as f64) as f32
    }
    #[inline(always)]
    fn unit_div<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
        f64_unit_div(unit, self as f64) as f32
    }
}

#[cfg(feature = "autodiff")]
mod autodiff_repr {
    use super::*;
    use broomstick_differentiation::{Dual as BDual, Jet};

    macro_rules! impl_broomstick_ad {
        ($f:ty) => {
            impl ScalarMul for BDual<$f> {
                #[inline]
                fn scalar_mul(self, rhs: Self) -> Self {
                    self.mul_recovered(rhs)
                }
            }
            impl ScalarDiv for BDual<$f> {
                #[inline]
                fn scalar_div(self, rhs: Self) -> Self {
                    self.div_recovered(rhs)
                }
            }
            impl UnitScaleScalar for BDual<$f> {
                #[inline]
                fn scale_to_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
                    BDual::new(self.value.scale_to_si(unit), self.tangent.scale_to_si(unit))
                }
                #[inline]
                fn scale_from_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
                    BDual::new(
                        self.value.scale_from_si(unit),
                        self.tangent.scale_from_si(unit),
                    )
                }
                #[inline]
                fn unit_div<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
                    let s = unit.scale() as $f;
                    BDual::constant(s).div_recovered(self)
                }
            }

            impl<const N: usize> ScalarMul for Jet<$f, N> {
                #[inline]
                fn scalar_mul(self, rhs: Self) -> Self {
                    self * rhs
                }
            }
            impl<const N: usize> ScalarDiv for Jet<$f, N> {
                #[inline]
                fn scalar_div(self, rhs: Self) -> Self {
                    self / rhs
                }
            }
            impl<const N: usize> UnitScaleScalar for Jet<$f, N> {
                #[inline]
                fn scale_to_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
                    Jet::new(
                        self.value.scale_to_si(unit),
                        self.partials.map(|p| p.scale_to_si(unit)),
                    )
                }
                #[inline]
                fn scale_from_si<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
                    Jet::new(
                        self.value.scale_from_si(unit),
                        self.partials.map(|p| p.scale_from_si(unit)),
                    )
                }
                #[inline]
                fn unit_div<U, S: UnitSpec>(self, unit: &Unit<U, S>) -> Self {
                    let s = unit.scale() as $f;
                    Jet::constant(s) / self
                }
            }

            impl<K: LinearKind> Quantity<K, BDual<$f>> {
                /// Construct a differentiated quantity from a primal value and directional tangent.
                #[inline]
                pub const fn from_dual(value: Quantity<K, $f>, tangent: Quantity<K, $f>) -> Self {
                    Self::from_repr(BDual::new(value.0, tangent.0))
                }

                /// Lift a constant quantity with zero tangent.
                #[inline]
                pub const fn constant_dual(value: Quantity<K, $f>) -> Self {
                    Self::from_repr(BDual::new(value.0, 0.0))
                }

                /// Primal quantity value.
                #[inline]
                pub const fn value(self) -> Quantity<K, $f> {
                    Quantity::from_repr(self.0.value)
                }

                /// Directional derivative of the same quantity kind.
                #[inline]
                pub const fn tangent(self) -> Quantity<K, $f> {
                    Quantity::from_repr(self.0.tangent)
                }
            }

            impl<K: LinearKind, const N: usize> Quantity<K, Jet<$f, N>> {
                /// Construct a multi-tangent quantity from a primal value and `N` partial derivatives.
                #[inline]
                pub fn from_jet(value: Quantity<K, $f>, partials: [Quantity<K, $f>; N]) -> Self {
                    Self::from_repr(Jet::new(value.0, partials.map(|p| p.0)))
                }

                /// Primal quantity value.
                #[inline]
                pub const fn value(self) -> Quantity<K, $f> {
                    Quantity::from_repr(self.0.value)
                }

                /// Array of `N` first-order partial derivatives of the same quantity kind.
                #[inline]
                pub fn partials(self) -> [Quantity<K, $f>; N] {
                    self.0.partials.map(Quantity::from_repr)
                }
            }

            impl<K: LinearKind> Mul<BDual<$f>> for Quantity<K, BDual<$f>> {
                type Output = Self;
                #[inline]
                fn mul(self, rhs: BDual<$f>) -> Self {
                    Self::from_repr(self.0.mul_recovered(rhs))
                }
            }
            impl<K: LinearKind> Mul<Quantity<K, BDual<$f>>> for BDual<$f> {
                type Output = Quantity<K, BDual<$f>>;
                #[inline]
                fn mul(self, rhs: Quantity<K, BDual<$f>>) -> Self::Output {
                    rhs * self
                }
            }
            impl<K: LinearKind> Div<BDual<$f>> for Quantity<K, BDual<$f>> {
                type Output = Self;
                #[inline]
                fn div(self, rhs: BDual<$f>) -> Self {
                    Self::from_repr(self.0.div_recovered(rhs))
                }
            }
            impl<K: ReciprocalKind> Div<Quantity<K, BDual<$f>>> for BDual<$f> {
                type Output = Quantity<K::Output, BDual<$f>>;
                #[inline]
                fn div(self, rhs: Quantity<K, BDual<$f>>) -> Self::Output {
                    Quantity::from_repr(self.div_recovered(rhs.0))
                }
            }
            impl<K: LinearKind, P, S: UnitSpec> Mul<Unit<Quantity<K, P>, S>> for BDual<$f> {
                type Output = Quantity<K, BDual<$f>>;
                #[inline]
                fn mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    Quantity::from_repr(self.scale_to_si(&unit))
                }
            }
            impl<K: LinearKind, P, S: UnitSpec> UnitMul<Quantity<K, P>, S> for BDual<$f> {
                type Output = Quantity<K, BDual<$f>>;
                #[inline]
                fn unit_mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    self * unit
                }
            }

            impl<K: LinearKind, const N: usize> Mul<Jet<$f, N>> for Quantity<K, Jet<$f, N>> {
                type Output = Self;
                #[inline]
                fn mul(self, rhs: Jet<$f, N>) -> Self {
                    Self::from_repr(self.0 * rhs)
                }
            }
            impl<K: LinearKind, const N: usize> Mul<Quantity<K, Jet<$f, N>>> for Jet<$f, N> {
                type Output = Quantity<K, Jet<$f, N>>;
                #[inline]
                fn mul(self, rhs: Quantity<K, Jet<$f, N>>) -> Self::Output {
                    rhs * self
                }
            }
            impl<K: LinearKind, const N: usize> Div<Jet<$f, N>> for Quantity<K, Jet<$f, N>> {
                type Output = Self;
                #[inline]
                fn div(self, rhs: Jet<$f, N>) -> Self {
                    Self::from_repr(self.0 / rhs)
                }
            }
            impl<K: ReciprocalKind, const N: usize> Div<Quantity<K, Jet<$f, N>>> for Jet<$f, N> {
                type Output = Quantity<K::Output, Jet<$f, N>>;
                #[inline]
                fn div(self, rhs: Quantity<K, Jet<$f, N>>) -> Self::Output {
                    Quantity::from_repr(self / rhs.0)
                }
            }
            impl<K: LinearKind, P, S: UnitSpec, const N: usize> Mul<Unit<Quantity<K, P>, S>>
                for Jet<$f, N>
            {
                type Output = Quantity<K, Jet<$f, N>>;
                #[inline]
                fn mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    Quantity::from_repr(self.scale_to_si(&unit))
                }
            }
            impl<K: LinearKind, P, S: UnitSpec, const N: usize> UnitMul<Quantity<K, P>, S>
                for Jet<$f, N>
            {
                type Output = Quantity<K, Jet<$f, N>>;
                #[inline]
                fn unit_mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    self * unit
                }
            }

            impl<K: LinearKind, P, S: UnitSpec> Mul<Unit<Quantity<K, P>, S>> for Number<BDual<$f>> {
                type Output = Quantity<K, BDual<$f>>;
                #[inline]
                fn mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    self.into_inner() * unit
                }
            }
            impl<K: LinearKind, P, S: UnitSpec> UnitMul<Quantity<K, P>, S> for Number<BDual<$f>> {
                type Output = Quantity<K, BDual<$f>>;
                #[inline]
                fn unit_mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    self * unit
                }
            }
            impl<K: ReciprocalKind, P, S: UnitSpec> Div<Unit<Quantity<K, P>, S>>
                for Number<BDual<$f>>
            {
                type Output = Quantity<K::Output, BDual<$f>>;
                #[inline]
                fn div(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    Quantity::from_repr(self.into_inner().scale_from_si(&unit))
                }
            }

            impl<K: LinearKind, P, S: UnitSpec, const N: usize> Mul<Unit<Quantity<K, P>, S>>
                for Number<Jet<$f, N>>
            {
                type Output = Quantity<K, Jet<$f, N>>;
                #[inline]
                fn mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    self.into_inner() * unit
                }
            }
            impl<K: LinearKind, P, S: UnitSpec, const N: usize> UnitMul<Quantity<K, P>, S>
                for Number<Jet<$f, N>>
            {
                type Output = Quantity<K, Jet<$f, N>>;
                #[inline]
                fn unit_mul(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    self * unit
                }
            }
            impl<K: ReciprocalKind, P, S: UnitSpec, const N: usize> Div<Unit<Quantity<K, P>, S>>
                for Number<Jet<$f, N>>
            {
                type Output = Quantity<K::Output, Jet<$f, N>>;
                #[inline]
                fn div(self, unit: Unit<Quantity<K, P>, S>) -> Self::Output {
                    Quantity::from_repr(self.into_inner().scale_from_si(&unit))
                }
            }
        };
    }

    impl_broomstick_ad!(f32);
    impl_broomstick_ad!(f64);

    impl<K: LinearKind, F: RealScalar, const N: usize> Quantity<K, Jet<F, N>> {
        /// Construct a quantity from a raw canonical-SI [`Jet`].
        #[inline]
        pub const fn from_raw_jet(jet: Jet<F, N>) -> Self {
            Self::from_repr(jet)
        }

        /// Lift a constant quantity with all partial derivatives equal to zero.
        #[inline]
        pub fn constant_jet(value: Quantity<K, F>) -> Self {
            Self::from_repr(Jet::constant(value.0))
        }

        /// Seed input lane `index` with a unit canonical-SI partial derivative.
        #[inline]
        pub fn variable_jet(value: Quantity<K, F>, index: usize) -> Self {
            Self::from_repr(Jet::variable(value.0, index))
        }

        /// Extract the underlying canonical-SI [`Jet`].
        #[inline]
        pub const fn into_jet(self) -> Jet<F, N> {
            self.0
        }
    }
}

// ── Zero / One / Additive / Multiplicative Arithmetic ────────────────────────

impl<K, R: Zero> Quantity<K, R> {
    /// Additive identity (zero) of this quantity kind.
    pub const ZERO: Self = Self(R::ZERO, PhantomData);
}

impl<K, R: Zero> Zero for Quantity<K, R> {
    const ZERO: Self = Self(R::ZERO, PhantomData);

    #[inline]
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
}

#[cfg(feature = "num-traits")]
impl<K, R: Zero> num_traits::Zero for Quantity<K, R> {
    fn zero() -> Self {
        Self::ZERO
    }
    fn is_zero(&self) -> bool {
        Zero::is_zero(self)
    }
}

impl<R: One + PartialEq + ScalarMul> One for Quantity<kinds::Ratio, R> {
    const ONE: Self = Self(R::ONE, PhantomData);

    #[inline]
    fn is_one(&self) -> bool {
        self.0.is_one()
    }
}

#[cfg(feature = "num-traits")]
impl<R: One + PartialEq + ScalarMul> num_traits::One for Quantity<kinds::Ratio, R> {
    fn one() -> Self {
        <Self as One>::ONE
    }
    fn is_one(&self) -> bool {
        One::is_one(self)
    }
}

impl<K, R: Add<Output = R>> Add for Quantity<K, R> {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::from_repr(self.0 + rhs.0)
    }
}

impl<K, R: Sub<Output = R>> Sub for Quantity<K, R> {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self::from_repr(self.0 - rhs.0)
    }
}

impl<K, R: AddAssign> AddAssign for Quantity<K, R> {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}

impl<K, R: SubAssign> SubAssign for Quantity<K, R> {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= rhs.0;
    }
}

impl<K, R: Neg<Output = R>> Neg for Quantity<K, R> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self::from_repr(-self.0)
    }
}

// Blanket kind algebra rules that apply to every LinearKind (including user-defined kinds).
impl<K: LinearKind> DivKind<K> for K {
    type Output = kinds::Number;
}

impl<K: LinearKind> MulKind<kinds::Ratio> for K {
    type Output = K;
}

// Quantity * Quantity and Quantity / Quantity
impl<A, B, R> Mul<Quantity<B, R>> for Quantity<A, R>
where
    A: MulKind<B>,
    A::Output: KindOutput<R>,
    R: ScalarMul,
{
    type Output = <A::Output as KindOutput<R>>::Value;

    #[inline(always)]
    fn mul(self, rhs: Quantity<B, R>) -> Self::Output {
        <A::Output as KindOutput<R>>::from_repr(self.0.scalar_mul(rhs.0))
    }
}

impl<A, B, R> Div<Quantity<B, R>> for Quantity<A, R>
where
    A: DivKind<B>,
    A::Output: KindOutput<R>,
    R: ScalarDiv,
{
    type Output = <A::Output as KindOutput<R>>::Value;

    #[inline(always)]
    fn div(self, rhs: Quantity<B, R>) -> Self::Output {
        <A::Output as KindOutput<R>>::from_repr(self.0.scalar_div(rhs.0))
    }
}

impl<K: LinearKind, R: ScalarMul> MulAssign<Quantity<kinds::Ratio, R>> for Quantity<K, R> {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Quantity<kinds::Ratio, R>) {
        self.0 = self.0.scalar_mul(rhs.0);
    }
}

impl<K: LinearKind, R: ScalarDiv> DivAssign<Quantity<kinds::Ratio, R>> for Quantity<K, R> {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Quantity<kinds::Ratio, R>) {
        self.0 = self.0.scalar_div(rhs.0);
    }
}

// Number<R> * Quantity<K, R>, Quantity<K, R> * Number<R>, Quantity<K, R> / Number<R>, Number<R> / Quantity<K, R>
impl<K: LinearKind, R: ScalarMul> Mul<Number<R>> for Quantity<K, R> {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Number<R>) -> Self {
        Self::from_repr(self.0.scalar_mul(rhs.into_inner()))
    }
}

impl<K: LinearKind, R: ScalarMul> Mul<Quantity<K, R>> for Number<R> {
    type Output = Quantity<K, R>;

    #[inline(always)]
    fn mul(self, rhs: Quantity<K, R>) -> Self::Output {
        Quantity::from_repr(self.into_inner().scalar_mul(rhs.0))
    }
}

impl<K: LinearKind, R: ScalarDiv> Div<Number<R>> for Quantity<K, R> {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: Number<R>) -> Self {
        Self::from_repr(self.0.scalar_div(rhs.into_inner()))
    }
}

impl<K: ReciprocalKind, R: ScalarDiv> Div<Quantity<K, R>> for Number<R> {
    type Output = Quantity<K::Output, R>;

    #[inline(always)]
    fn div(self, rhs: Quantity<K, R>) -> Self::Output {
        Quantity::from_repr(self.into_inner().scalar_div(rhs.0))
    }
}

impl<K: LinearKind, R: ScalarMul> MulAssign<Number<R>> for Quantity<K, R> {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Number<R>) {
        self.0 = self.0.scalar_mul(rhs.into_inner());
    }
}

impl<K: LinearKind, R: ScalarDiv> DivAssign<Number<R>> for Quantity<K, R> {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Number<R>) {
        self.0 = self.0.scalar_div(rhs.into_inner());
    }
}

// ── Unit Arithmetic (replaces ~7,200 lines of generated unit_arithmetic.rs) ──

impl<A, B, P, L, R> UnitMul<Quantity<A, P>, L> for Unit<Quantity<B, P>, R>
where
    A: MulKind<B>,
    L: UnitSpec,
    R: UnitSpec,
    A::Output: UnitKindOutput<P, L, R, false>,
{
    type Output = <A::Output as UnitKindOutput<P, L, R, false>>::Output;

    #[inline(always)]
    fn unit_mul(self, left: Unit<Quantity<A, P>, L>) -> Self::Output {
        <A::Output as UnitKindOutput<P, L, R, false>>::from_units(left.spec, self.spec)
    }
}

impl<A, B, P, L, R> UnitDiv<Quantity<A, P>, L> for Unit<Quantity<B, P>, R>
where
    A: DivKind<B>,
    L: UnitSpec,
    R: UnitSpec,
    A::Output: UnitKindOutput<P, L, R, true>,
{
    type Output = <A::Output as UnitKindOutput<P, L, R, true>>::Output;

    #[inline(always)]
    fn unit_div(self, left: Unit<Quantity<A, P>, L>) -> Self::Output {
        <A::Output as UnitKindOutput<P, L, R, true>>::from_units(left.spec, self.spec)
    }
}

impl<A, B, P, R, S> Mul<Unit<Quantity<B, P>, S>> for Quantity<A, R>
where
    A: MulKind<B>,
    A::Output: KindOutput<R>,
    R: UnitScaleScalar,
    S: UnitSpec,
{
    type Output = <A::Output as KindOutput<R>>::Value;

    #[inline(always)]
    fn mul(self, unit: Unit<Quantity<B, P>, S>) -> Self::Output {
        <A::Output as KindOutput<R>>::from_repr(self.0.scale_to_si(&unit))
    }
}

impl<A, B, P, R, S> Div<Unit<Quantity<B, P>, S>> for Quantity<A, R>
where
    A: DivKind<B>,
    A::Output: KindOutput<R>,
    R: UnitScaleScalar,
    S: UnitSpec,
{
    type Output = <A::Output as KindOutput<R>>::Value;

    #[inline(always)]
    fn div(self, unit: Unit<Quantity<B, P>, S>) -> Self::Output {
        <A::Output as KindOutput<R>>::from_repr(self.0.scale_from_si(&unit))
    }
}

impl<A, B, P, R, S> UnitMul<Quantity<A, P>, S> for Quantity<B, R>
where
    A: MulKind<B>,
    A::Output: KindOutput<R>,
    R: UnitScaleScalar,
    S: UnitSpec,
{
    type Output = <A::Output as KindOutput<R>>::Value;

    #[inline(always)]
    fn unit_mul(self, unit: Unit<Quantity<A, P>, S>) -> Self::Output {
        <A::Output as KindOutput<R>>::from_repr(self.0.scale_to_si(&unit))
    }
}

impl<A, B, P, R, S> UnitDiv<Quantity<A, P>, S> for Quantity<B, R>
where
    A: DivKind<B>,
    A::Output: KindOutput<R>,
    R: UnitScaleScalar,
    S: UnitSpec,
{
    type Output = <A::Output as KindOutput<R>>::Value;

    #[inline(always)]
    fn unit_div(self, unit: Unit<Quantity<A, P>, S>) -> Self::Output {
        <A::Output as KindOutput<R>>::from_repr(self.0.unit_div(&unit))
    }
}
