//! Checked operations shared by ordinary and differentiable quantity families.

use super::DifferentiationError as Error;
use crate::Magnitude;

use crate::{Coordinate, Number};

/// Trigonometry supported by ordinary angles and typed dual angles.
pub trait Trig {
    type Output: Copy;

    fn sin_cos(self) -> (Self::Output, Self::Output);

    fn sin(self) -> Self::Output
    where
        Self: Sized,
    {
        self.sin_cos().0
    }
    fn cos(self) -> Self::Output
    where
        Self: Sized,
    {
        self.sin_cos().1
    }
}

impl Trig for crate::f64::Angle {
    type Output = crate::Number<f64>;

    fn sin_cos(self) -> (Self::Output, Self::Output) {
        self.sin_cos()
    }
}

impl Trig for crate::f32::Angle {
    type Output = crate::Number<f32>;

    fn sin_cos(self) -> (Self::Output, Self::Output) {
        self.sin_cos()
    }
}

/// Checked piecewise operations. Ordinary boundary values are allowed. For duals,
/// zero in abs, equal operands in min/max, and clamp boundaries return
/// `Nondifferentiable`, even with a zero seed. Nonfinite inputs are rejected.
/// Clamps propagate the selected bound's tangent.
pub trait CheckedBranch: Copy {
    fn try_abs(self) -> Result<Self, Error>;
    fn try_min(self, other: Self) -> Result<Self, Error>;
    fn try_max(self, other: Self) -> Result<Self, Error>;
    fn try_clamp(self, lower: Self, upper: Self) -> Result<Self, Error>;
}

impl<V: Coordinate> CheckedBranch for V {
    fn try_abs(self) -> Result<Self, Error> {
        let x = self.into_si();
        super::finite(&[x])?;
        Ok(V::from_si(x.abs()))
    }
    fn try_min(self, other: Self) -> Result<Self, Error> {
        let (a, b) = (self.into_si(), other.into_si());
        super::finite(&[a, b])?;
        Ok(if a < b { self } else { other })
    }
    fn try_max(self, other: Self) -> Result<Self, Error> {
        let (a, b) = (self.into_si(), other.into_si());
        super::finite(&[a, b])?;
        Ok(if a > b { self } else { other })
    }
    fn try_clamp(self, lower: Self, upper: Self) -> Result<Self, Error> {
        let (x, lo, hi) = (self.into_si(), lower.into_si(), upper.into_si());
        super::finite(&[x, lo, hi])?;
        if lo > hi {
            return Err(Error::OutsideDomain);
        }
        Ok(if x < lo {
            lower
        } else if x > hi {
            upper
        } else {
            self
        })
    }
}

/// Checked square root. Negative values are outside the domain. Ordinary zero
/// succeeds; its dual has no supported finite derivative, even with a zero seed.
pub trait SquareRoot {
    type Output;
    fn try_sqrt(self) -> Result<Self::Output, Error>;
}

/// Checked dimensionless elementary functions in the selected working precision.
/// Exponential derivatives retain a separate binary exponent until the final
/// product is rounded, so primal underflow need not erase a nonzero derivative.
pub trait RealFunctions: SquareRoot<Output = Self> + Sized {
    fn try_exp(self) -> Result<Self, Error>;
    fn try_exp2(self) -> Result<Self, Error>;
    fn try_exp_m1(self) -> Result<Self, Error>;
    fn try_ln(self) -> Result<Self, Error>;
    fn try_ln_1p(self) -> Result<Self, Error>;
    fn try_log2(self) -> Result<Self, Error>;
    fn try_log10(self) -> Result<Self, Error>;
    fn try_cbrt(self) -> Result<Self, Error>;
    fn try_powi(self, exponent: i32) -> Result<Self, Error>;
    fn try_powf(self, exponent: Self) -> Result<Self, Error>;
    fn try_sin(self) -> Result<Self, Error>;
    fn try_cos(self) -> Result<Self, Error>;
    fn try_tan(self) -> Result<Self, Error>;
    fn try_asin(self) -> Result<Self, Error>;
    fn try_acos(self) -> Result<Self, Error>;
    fn try_atan(self) -> Result<Self, Error>;
    fn try_sinh(self) -> Result<Self, Error>;
    fn try_cosh(self) -> Result<Self, Error>;
    fn try_tanh(self) -> Result<Self, Error>;
    fn try_asinh(self) -> Result<Self, Error>;
    fn try_acosh(self) -> Result<Self, Error>;
    fn try_atanh(self) -> Result<Self, Error>;
}

macro_rules! real_functions {
    ($scalar:ty) => {
        impl SquareRoot for $scalar {
            type Output = Self;
            fn try_sqrt(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if self < 0.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(self.sqrt())
            }
        }
        impl RealFunctions for $scalar {
            fn try_exp(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                let value = self.exp();
                super::finite(&[value])?;
                Ok(value)
            }
            fn try_exp2(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                let value = self.exp2();
                super::finite(&[value])?;
                Ok(value)
            }
            fn try_exp_m1(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                let value = self.exp_m1();
                super::finite(&[value])?;
                Ok(value)
            }
            fn try_ln(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if self <= 0.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(self.ln())
            }
            fn try_ln_1p(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if self <= -1.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(self.ln_1p())
            }
            fn try_log2(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if self <= 0.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(self.log2())
            }
            fn try_log10(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if self <= 0.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(self.log10())
            }
            fn try_cbrt(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                Ok(self.cbrt())
            }
            fn try_powi(self, exponent: i32) -> Result<Self, Error> {
                super::finite(&[self])?;
                if exponent < 0 && self == 0.0 {
                    return Err(Error::OutsideDomain);
                }
                let value = broomstick_core::Elementary::powi(self, exponent);
                super::finite(&[value])?;
                Ok(value)
            }
            fn try_powf(self, exponent: Self) -> Result<Self, Error> {
                super::finite(&[self, exponent])?;
                if self < 0.0 || (self == 0.0 && exponent < 0.0) {
                    return Err(Error::OutsideDomain);
                }
                let value = self.powf(exponent);
                super::finite(&[value])?;
                Ok(value)
            }
            fn try_sin(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                Ok(self.sin())
            }
            fn try_cos(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                Ok(self.cos())
            }
            fn try_tan(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                let value = self.tan();
                super::finite(&[value])?;
                Ok(value)
            }
            fn try_asin(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if self.abs() > 1.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(self.asin())
            }
            fn try_acos(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if self.abs() > 1.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(self.acos())
            }
            fn try_atan(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                Ok(self.atan())
            }
            fn try_sinh(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                let value = self.sinh();
                super::finite(&[value])?;
                Ok(value)
            }
            fn try_cosh(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                let value = self.cosh();
                super::finite(&[value])?;
                Ok(value)
            }
            fn try_tanh(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                Ok(self.tanh())
            }
            fn try_asinh(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                Ok(self.asinh())
            }
            fn try_acosh(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if self < 1.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(self.acosh())
            }
            fn try_atanh(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if self.abs() >= 1.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(self.atanh())
            }
        }
    };
}
real_functions!(f32);
real_functions!(f64);

impl<K: crate::SqrtKind, F: crate::RealScalar> SquareRoot for crate::Quantity<K, F>
where
    F: SquareRoot<Output = F>,
{
    type Output = crate::Quantity<K::Output, F>;

    fn try_sqrt(self) -> Result<Self::Output, Error> {
        let value = SquareRoot::try_sqrt(self.0)?;
        Ok(crate::Quantity::from_repr(value))
    }
}

#[cfg(feature = "autodiff")]
impl<K: crate::SqrtKind, F: crate::RealScalar> SquareRoot
    for crate::differentiation::Dual<crate::Quantity<K, F>, crate::Quantity<K, F>>
where
    crate::differentiation::Dual<F, F>: SquareRoot<Output = crate::differentiation::Dual<F, F>>,
{
    type Output =
        crate::differentiation::Dual<crate::Quantity<K::Output, F>, crate::Quantity<K::Output, F>>;

    fn try_sqrt(self) -> Result<Self::Output, Error> {
        use crate::differentiation::Dual;
        let root = SquareRoot::try_sqrt(Dual::new(self.value.0, self.tangent.0))?;
        Ok(Dual::new(
            crate::Quantity::from_repr(root.value),
            crate::Quantity::from_repr(root.tangent),
        ))
    }
}

/// Thermodynamic temperature operations use the Kelvin origin for values and
/// temperature differences for tangents. Affine offsets never enter a tangent.
pub trait AbsoluteTemperature {
    type FourthPower;
    fn fourth_power(self) -> Self::FourthPower;
}

macro_rules! temperature {
    ($precision:ident, $scalar:ty) => {
        impl crate::family::ConstantRepresentation for crate::$precision::Temperature {
            fn constant_from_si(value: f64) -> Self {
                crate::$precision::kelvin.at(value as $scalar)
            }
        }

        impl AbsoluteTemperature for crate::$precision::Temperature {
            type FourthPower = crate::$precision::TemperatureFourthPower;
            fn fourth_power(self) -> Self::FourthPower {
                self.fourth_power()
            }
        }
    };
}
temperature!(f32, f32);
temperature!(f64, f64);

impl<R: SquareRoot<Output = R>> SquareRoot for Number<R> {
    type Output = Self;
    fn try_sqrt(self) -> Result<Self, Error> {
        self.into_inner().try_sqrt().map(Self::from_inner)
    }
}

impl<R: RealFunctions> RealFunctions for Number<R> {
    fn try_exp(self) -> Result<Self, Error> {
        self.into_inner().try_exp().map(Self::from_inner)
    }
    fn try_exp2(self) -> Result<Self, Error> {
        self.into_inner().try_exp2().map(Self::from_inner)
    }
    fn try_exp_m1(self) -> Result<Self, Error> {
        self.into_inner().try_exp_m1().map(Self::from_inner)
    }
    fn try_ln(self) -> Result<Self, Error> {
        self.into_inner().try_ln().map(Self::from_inner)
    }
    fn try_ln_1p(self) -> Result<Self, Error> {
        self.into_inner().try_ln_1p().map(Self::from_inner)
    }
    fn try_log2(self) -> Result<Self, Error> {
        self.into_inner().try_log2().map(Self::from_inner)
    }
    fn try_log10(self) -> Result<Self, Error> {
        self.into_inner().try_log10().map(Self::from_inner)
    }
    fn try_cbrt(self) -> Result<Self, Error> {
        self.into_inner().try_cbrt().map(Self::from_inner)
    }
    fn try_powi(self, exponent: i32) -> Result<Self, Error> {
        self.into_inner().try_powi(exponent).map(Self::from_inner)
    }
    fn try_powf(self, exponent: Self) -> Result<Self, Error> {
        self.into_inner()
            .try_powf(exponent.into_inner())
            .map(Self::from_inner)
    }
    fn try_sin(self) -> Result<Self, Error> {
        self.into_inner().try_sin().map(Self::from_inner)
    }
    fn try_cos(self) -> Result<Self, Error> {
        self.into_inner().try_cos().map(Self::from_inner)
    }
    fn try_tan(self) -> Result<Self, Error> {
        self.into_inner().try_tan().map(Self::from_inner)
    }
    fn try_asin(self) -> Result<Self, Error> {
        self.into_inner().try_asin().map(Self::from_inner)
    }
    fn try_acos(self) -> Result<Self, Error> {
        self.into_inner().try_acos().map(Self::from_inner)
    }
    fn try_atan(self) -> Result<Self, Error> {
        self.into_inner().try_atan().map(Self::from_inner)
    }
    fn try_sinh(self) -> Result<Self, Error> {
        self.into_inner().try_sinh().map(Self::from_inner)
    }
    fn try_cosh(self) -> Result<Self, Error> {
        self.into_inner().try_cosh().map(Self::from_inner)
    }
    fn try_tanh(self) -> Result<Self, Error> {
        self.into_inner().try_tanh().map(Self::from_inner)
    }
    fn try_asinh(self) -> Result<Self, Error> {
        self.into_inner().try_asinh().map(Self::from_inner)
    }
    fn try_acosh(self) -> Result<Self, Error> {
        self.into_inner().try_acosh().map(Self::from_inner)
    }
    fn try_atanh(self) -> Result<Self, Error> {
        self.into_inner().try_atanh().map(Self::from_inner)
    }
}
