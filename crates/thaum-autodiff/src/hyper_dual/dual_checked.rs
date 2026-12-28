use thaum::{Elementary, Float, Magnitude};

use super::DualRevVar;
use crate::{CheckedBranch, DifferentiationError as Error, RealFunctions, SquareRoot};

#[inline]
fn check_dual_rev<F: Float>(value: DualRevVar<'_, F>) -> Result<DualRevVar<'_, F>, Error> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::NonFinite)
    }
}

macro_rules! impl_checked_dual_rev {
    ($scalar:ty) => {
        impl CheckedBranch for DualRevVar<'_, $scalar> {
            fn try_abs(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if self.value() == 0.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_dual_rev(self.abs())
            }

            fn try_min(self, other: Self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                let _ = check_dual_rev(other)?;

                if self.value() == other.value() {
                    return Err(Error::Nondifferentiable);
                }

                Ok(if self.value() < other.value() {
                    self
                } else {
                    other
                })
            }

            fn try_max(self, other: Self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                let _ = check_dual_rev(other)?;

                if self.value() == other.value() {
                    return Err(Error::Nondifferentiable);
                }

                Ok(if self.value() > other.value() {
                    self
                } else {
                    other
                })
            }

            fn try_clamp(self, lower: Self, upper: Self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                let _ = check_dual_rev(lower)?;
                let _ = check_dual_rev(upper)?;

                if lower.value() > upper.value() {
                    return Err(Error::OutsideDomain);
                }

                if lower.value() == upper.value()
                    || self.value() == lower.value()
                    || self.value() == upper.value()
                {
                    return Err(Error::Nondifferentiable);
                }

                Ok(if self.value() < lower.value() {
                    lower
                } else if self.value() > upper.value() {
                    upper
                } else {
                    self
                })
            }
        }

        impl SquareRoot for DualRevVar<'_, $scalar> {
            type Output = Self;

            fn try_sqrt(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if self.value() < 0.0 {
                    return Err(Error::OutsideDomain);
                }

                if self.value() == 0.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_dual_rev(self.sqrt())
            }
        }

        impl RealFunctions for DualRevVar<'_, $scalar> {
            fn try_exp(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.exp())
            }

            fn try_exp2(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.exp2())
            }

            fn try_exp_m1(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.exp_m1())
            }

            fn try_ln(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if self.value() <= 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_dual_rev(self.ln())
            }

            fn try_ln_1p(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if self.value() <= -1.0 {
                    return Err(Error::OutsideDomain);
                }

                check_dual_rev(self.ln_1p())
            }

            fn try_log2(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if self.value() <= 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_dual_rev(self.log2())
            }

            fn try_log10(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if self.value() <= 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_dual_rev(self.log10())
            }

            fn try_cbrt(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if self.value() == 0.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_dual_rev(self.cbrt())
            }

            fn try_powi(self, exponent: i32) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if exponent < 0 && self.value() == 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_dual_rev(self.powi(exponent))
            }

            fn try_powf(self, exponent: Self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                let _ = check_dual_rev(exponent)?;

                if self.value() < 0.0 || (self.value() == 0.0 && exponent.value() < 0.0) {
                    return Err(Error::OutsideDomain);
                }

                if self.value() == 0.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_dual_rev(self.pow_var(exponent))
            }

            fn try_sin(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.sin())
            }

            fn try_cos(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.cos())
            }

            fn try_tan(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if Elementary::cos(self.value()) == 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_dual_rev(self.tan())
            }

            fn try_asin(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                let mag = Magnitude::abs(self.value());

                if mag > 1.0 {
                    return Err(Error::OutsideDomain);
                }

                if mag == 1.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_dual_rev(self.asin())
            }

            fn try_acos(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                let mag = Magnitude::abs(self.value());

                if mag > 1.0 {
                    return Err(Error::OutsideDomain);
                }

                if mag == 1.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_dual_rev(self.acos())
            }

            fn try_atan(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.atan())
            }

            fn try_sinh(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.sinh())
            }

            fn try_cosh(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.cosh())
            }

            fn try_tanh(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.tanh())
            }

            fn try_asinh(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;
                check_dual_rev(self.asinh())
            }

            fn try_acosh(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if self.value() < 1.0 {
                    return Err(Error::OutsideDomain);
                }

                if self.value() == 1.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_dual_rev(self.acosh())
            }

            fn try_atanh(self) -> Result<Self, Error> {
                let _ = check_dual_rev(self)?;

                if Magnitude::abs(self.value()) >= 1.0 {
                    return Err(Error::OutsideDomain);
                }

                check_dual_rev(self.atanh())
            }
        }
    };
}

impl_checked_dual_rev!(f32);
impl_checked_dual_rev!(f64);
