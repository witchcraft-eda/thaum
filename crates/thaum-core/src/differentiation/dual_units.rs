//! Linear unit arithmetic keeps the value's family and treats units as fixed scales.

use core::ops::{Div, Mul, Neg};

use super::{Dual, DualResult};
use crate::{Number, Unit, UnitDiv, UnitMul};

/// Adapt raw dimensionless components to Number before applying a unit. Physical
/// quantities keep their nominal kind, including tangents whose kind differs.
#[doc(hidden)]
pub trait UnitOperand: Copy {
    type Value: Copy;
    fn unit_operand(self) -> Self::Value;
}

macro_rules! primitive_operand {
    ($scalar:ty) => {
        impl UnitOperand for $scalar {
            type Value = Number<Self>;

            fn unit_operand(self) -> Self::Value {
                Number::from_inner(self)
            }
        }
    };
}
primitive_operand!(f32);
primitive_operand!(f64);

impl<R: Copy> UnitOperand for Number<R> {
    type Value = Self;

    fn unit_operand(self) -> Self {
        self
    }
}

macro_rules! right_operation {
    ($trait:ident, $method:ident, $op:tt) => {
        impl<V: UnitOperand, D: UnitOperand, U: Copy, S: crate::UnitSpec> $trait<Unit<U, S>> for Dual<V, D>
        where
            V::Value: $trait<Unit<U, S>>,
            D::Value: $trait<Unit<U, S>>,
            <V::Value as $trait<Unit<U, S>>>::Output: DualResult<<D::Value as $trait<Unit<U, S>>>::Output>,
        {
            type Output = <<V::Value as $trait<Unit<U, S>>>::Output as DualResult<
                <D::Value as $trait<Unit<U, S>>>::Output,
            >>::Output;

            fn $method(self, unit: Unit<U, S>) -> Self::Output {
                (self.value.unit_operand() $op unit)
                    .with_tangent(self.tangent.unit_operand() $op unit)
            }
        }

        impl<V, D, U, S: crate::UnitSpec> $trait<Unit<U, S>> for Number<Dual<V, D>>
        where Dual<V, D>: $trait<Unit<U, S>> {
            type Output = <Dual<V, D> as $trait<Unit<U, S>>>::Output;

            fn $method(self, unit: Unit<U, S>) -> Self::Output {
                self.into_inner() $op unit
            }
        }
    };
}
right_operation!(Mul, mul, *);
right_operation!(Div, div, /);

impl<V: UnitOperand, D: UnitOperand, U: Copy, S: crate::UnitSpec> UnitMul<U, S> for Dual<V, D>
where
    V::Value: UnitMul<U, S>,
    D::Value: UnitMul<U, S>,
    <V::Value as UnitMul<U, S>>::Output: DualResult<<D::Value as UnitMul<U, S>>::Output>,
{
    type Output = <<V::Value as UnitMul<U, S>>::Output as DualResult<
        <D::Value as UnitMul<U, S>>::Output,
    >>::Output;

    fn unit_mul(self, unit: Unit<U, S>) -> Self::Output {
        (unit * self.value.unit_operand()).with_tangent(unit * self.tangent.unit_operand())
    }
}

impl<V: UnitOperand, D: UnitOperand, U, S: crate::UnitSpec> UnitDiv<U, S> for Dual<V, D>
where
    V::Value: UnitDiv<U, S>,
    D::Value: Div<V::Value>,
    <V::Value as UnitDiv<U, S>>::Output: Copy + Mul<<D::Value as Div<V::Value>>::Output>,
    <<V::Value as UnitDiv<U, S>>::Output as Mul<<D::Value as Div<V::Value>>::Output>>::Output: Neg,
    <V::Value as UnitDiv<U, S>>::Output: DualResult<
        <<<V::Value as UnitDiv<U, S>>::Output as Mul<<D::Value as Div<V::Value>>::Output>>::Output as Neg>::Output,
    >,
{
    type Output = <<V::Value as UnitDiv<U, S>>::Output as DualResult<
        <<<V::Value as UnitDiv<U, S>>::Output as Mul<<D::Value as Div<V::Value>>::Output>>::Output as Neg>::Output,
    >>::Output;

    fn unit_div(self, unit: Unit<U, S>) -> Self::Output {
        let denominator = self.value.unit_operand();
        let value = unit / denominator;
        value.with_tangent(-(value * (self.tangent.unit_operand() / denominator)))
    }
}

impl<V, D, U, S: crate::UnitSpec> UnitMul<U, S> for Number<Dual<V, D>>
where
    Dual<V, D>: UnitMul<U, S>,
{
    type Output = <Dual<V, D> as UnitMul<U, S>>::Output;

    fn unit_mul(self, unit: Unit<U, S>) -> Self::Output {
        unit * self.into_inner()
    }
}

impl<V, D, U, S: crate::UnitSpec> UnitDiv<U, S> for Number<Dual<V, D>>
where
    Dual<V, D>: UnitDiv<U, S>,
{
    type Output = <Dual<V, D> as UnitDiv<U, S>>::Output;

    fn unit_div(self, unit: Unit<U, S>) -> Self::Output {
        unit / self.into_inner()
    }
}
