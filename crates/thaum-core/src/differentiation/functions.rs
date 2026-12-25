//! Checked operations shared by ordinary and differentiable quantity families.

use super::DifferentiationError as Error;
use crate::{Coordinate, Elementary, Magnitude, Number};

/// Trigonometry supported by ordinary angles and typed dual angles.
pub trait Trig {
    /// Dimensionless numeric representation returned by trigonometric functions.
    type Output: Copy;

    /// Compute `(sin(self), cos(self))` simultaneously.
    fn sin_cos(self) -> (Self::Output, Self::Output);

    /// Compute the sine of this angle.
    fn sin(self) -> Self::Output
    where
        Self: Sized,
    {
        self.sin_cos().0
    }

    /// Compute the cosine of this angle.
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
    /// Checked absolute value.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if `self` (or its tangent) is
    /// non-finite, or `DifferentiationError::Nondifferentiable` for dual inputs
    /// at zero.
    fn try_abs(self) -> Result<Self, Error>;

    /// Checked minimum of `self` and `other`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if either operand (or its
    /// tangent) is non-finite, or `DifferentiationError::Nondifferentiable` for
    /// dual inputs with equal primal values.
    fn try_min(self, other: Self) -> Result<Self, Error>;

    /// Checked maximum of `self` and `other`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if either operand (or its
    /// tangent) is non-finite, or `DifferentiationError::Nondifferentiable` for
    /// dual inputs with equal primal values.
    fn try_max(self, other: Self) -> Result<Self, Error>;

    /// Checked clamp of `self` to `[lower, upper]`, propagating the selected
    /// bound's tangent for dual inputs.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if any input or tangent is
    /// non-finite, `DifferentiationError::OutsideDomain` if `lower > upper`, or
    /// `DifferentiationError::Nondifferentiable` for dual inputs when
    /// `lower == upper` or `self` equals either bound.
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
    /// Quantity or scalar type produced by the square root.
    type Output;

    /// Compute the checked principal square root of `self`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input, result, or
    /// tangent is non-finite, `DifferentiationError::OutsideDomain` if `self`
    /// is negative, or `DifferentiationError::Nondifferentiable` for dual
    /// inputs at zero.
    fn try_sqrt(self) -> Result<Self::Output, Error>;
}

/// Checked dimensionless elementary functions in the selected working precision.
/// Exponential derivatives retain a separate binary exponent until the final
/// product is rounded, so primal underflow need not erase a nonzero derivative.
pub trait RealFunctions: SquareRoot<Output = Self> + Sized {
    /// Checked natural exponential `e^self`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input, result, or
    /// tangent is non-finite (including overflow).
    fn try_exp(self) -> Result<Self, Error>;

    /// Checked base-2 exponential `2^self`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input, result, or
    /// tangent is non-finite (including overflow).
    fn try_exp2(self) -> Result<Self, Error>;

    /// Checked `e^self - 1`, accurate near zero.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input, result, or
    /// tangent is non-finite (including overflow).
    fn try_exp_m1(self) -> Result<Self, Error>;

    /// Checked natural logarithm `ln(self)`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input or tangent is
    /// non-finite, or `DifferentiationError::OutsideDomain` if `self <= 0`.
    fn try_ln(self) -> Result<Self, Error>;

    /// Checked `ln(1 + self)`, accurate near zero.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input or tangent is
    /// non-finite, or `DifferentiationError::OutsideDomain` if `self <= -1`.
    fn try_ln_1p(self) -> Result<Self, Error>;

    /// Checked base-2 logarithm `log2(self)`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input or tangent is
    /// non-finite, or `DifferentiationError::OutsideDomain` if `self <= 0`.
    fn try_log2(self) -> Result<Self, Error>;

    /// Checked base-10 logarithm `log10(self)`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input or tangent is
    /// non-finite, or `DifferentiationError::OutsideDomain` if `self <= 0`.
    fn try_log10(self) -> Result<Self, Error>;

    /// Checked cube root `cbrt(self)`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input or tangent is
    /// non-finite, or `DifferentiationError::Nondifferentiable` for dual inputs
    /// at zero.
    fn try_cbrt(self) -> Result<Self, Error>;

    /// Checked integer power `self^exponent`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input, result, or
    /// tangent is non-finite (including overflow), or
    /// `DifferentiationError::OutsideDomain` if `self == 0` with `exponent < 0`.
    fn try_powi(self, exponent: i32) -> Result<Self, Error>;

    /// Checked floating-point power `self^exponent`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if an input, result, or
    /// tangent is non-finite, `DifferentiationError::OutsideDomain` if
    /// `self < 0` or `self == 0` with `exponent < 0`, or
    /// `DifferentiationError::Nondifferentiable` for dual inputs at `self == 0`
    /// when `exponent < 1` or `exponent` has a nonzero tangent.
    fn try_powf(self, exponent: Self) -> Result<Self, Error>;

    /// Checked sine `sin(self)` in radians.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input or tangent is
    /// non-finite.
    fn try_sin(self) -> Result<Self, Error>;

    /// Checked cosine `cos(self)` in radians.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input or tangent is
    /// non-finite.
    fn try_cos(self) -> Result<Self, Error>;

    /// Checked tangent `tan(self)` in radians.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input, result, or
    /// tangent is non-finite, or `DifferentiationError::OutsideDomain` at poles
    /// where `cos(self) == 0`.
    fn try_tan(self) -> Result<Self, Error>;

    /// Checked principal inverse sine `asin(self)`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input or tangent is
    /// non-finite, `DifferentiationError::OutsideDomain` if `|self| > 1`, or
    /// `DifferentiationError::Nondifferentiable` for dual inputs at
    /// `|self| == 1`.
    fn try_asin(self) -> Result<Self, Error>;

    /// Checked principal inverse cosine `acos(self)`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input or tangent is
    /// non-finite, `DifferentiationError::OutsideDomain` if `|self| > 1`, or
    /// `DifferentiationError::Nondifferentiable` for dual inputs at
    /// `|self| == 1`.
    fn try_acos(self) -> Result<Self, Error>;

    /// Checked principal inverse tangent `atan(self)`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input or tangent is
    /// non-finite.
    fn try_atan(self) -> Result<Self, Error>;

    /// Checked hyperbolic sine `sinh(self)`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input, result, or
    /// tangent is non-finite (including overflow).
    fn try_sinh(self) -> Result<Self, Error>;

    /// Checked hyperbolic cosine `cosh(self)`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input, result, or
    /// tangent is non-finite (including overflow).
    fn try_cosh(self) -> Result<Self, Error>;

    /// Checked hyperbolic tangent `tanh(self)`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input or tangent is
    /// non-finite.
    fn try_tanh(self) -> Result<Self, Error>;

    /// Checked inverse hyperbolic sine `asinh(self)`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input or tangent is
    /// non-finite.
    fn try_asinh(self) -> Result<Self, Error>;

    /// Checked inverse hyperbolic cosine `acosh(self)`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input or tangent is
    /// non-finite, `DifferentiationError::OutsideDomain` if `self < 1`, or
    /// `DifferentiationError::Nondifferentiable` for dual inputs at `self == 1`.
    fn try_acosh(self) -> Result<Self, Error>;

    /// Checked inverse hyperbolic tangent `atanh(self)`.
    ///
    /// # Errors
    ///
    /// Returns `DifferentiationError::NonFinite` if the input or tangent is
    /// non-finite, or `DifferentiationError::OutsideDomain` if `|self| >= 1`.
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
                Ok(Elementary::sqrt(self))
            }
        }
        impl RealFunctions for $scalar {
            fn try_exp(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                let value = Elementary::exp(self);
                super::finite(&[value])?;
                Ok(value)
            }
            fn try_exp2(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                let value = Elementary::exp2(self);
                super::finite(&[value])?;
                Ok(value)
            }
            fn try_exp_m1(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                let value = Elementary::exp_m1(self);
                super::finite(&[value])?;
                Ok(value)
            }
            fn try_ln(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if self <= 0.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(Elementary::ln(self))
            }
            fn try_ln_1p(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if self <= -1.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(Elementary::ln_1p(self))
            }
            fn try_log2(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if self <= 0.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(Elementary::log2(self))
            }
            fn try_log10(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if self <= 0.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(Elementary::log10(self))
            }
            fn try_cbrt(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                Ok(Elementary::cbrt(self))
            }
            fn try_powi(self, exponent: i32) -> Result<Self, Error> {
                super::finite(&[self])?;
                if exponent < 0 && self == 0.0 {
                    return Err(Error::OutsideDomain);
                }
                let value = Elementary::powi(self, exponent);
                super::finite(&[value])?;
                Ok(value)
            }
            fn try_powf(self, exponent: Self) -> Result<Self, Error> {
                super::finite(&[self, exponent])?;
                if self < 0.0 || (self == 0.0 && exponent < 0.0) {
                    return Err(Error::OutsideDomain);
                }
                let value = Elementary::powf(self, exponent);
                super::finite(&[value])?;
                Ok(value)
            }
            fn try_sin(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                Ok(Elementary::sin(self))
            }
            fn try_cos(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                Ok(Elementary::cos(self))
            }
            fn try_tan(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                let value = Elementary::tan(self);
                super::finite(&[value])?;
                Ok(value)
            }
            fn try_asin(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if Magnitude::abs(self) > 1.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(Elementary::asin(self))
            }
            fn try_acos(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if Magnitude::abs(self) > 1.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(Elementary::acos(self))
            }
            fn try_atan(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                Ok(Elementary::atan(self))
            }
            fn try_sinh(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                let value = Elementary::sinh(self);
                super::finite(&[value])?;
                Ok(value)
            }
            fn try_cosh(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                let value = Elementary::cosh(self);
                super::finite(&[value])?;
                Ok(value)
            }
            fn try_tanh(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                Ok(Elementary::tanh(self))
            }
            fn try_asinh(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                Ok(Elementary::asinh(self))
            }
            fn try_acosh(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if self < 1.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(Elementary::acosh(self))
            }
            fn try_atanh(self) -> Result<Self, Error> {
                super::finite(&[self])?;
                if Magnitude::abs(self) >= 1.0 {
                    return Err(Error::OutsideDomain);
                }
                Ok(Elementary::atanh(self))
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
    /// Representation of thermodynamic temperature raised to the fourth power (`T^4`).
    type FourthPower;

    /// Compute the fourth power of thermodynamic temperature using the Kelvin origin.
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
