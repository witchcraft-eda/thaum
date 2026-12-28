use thaum::{Elementary, Float, Magnitude};

use super::HyperDual;
use crate::{CheckedBranch, DifferentiationError as Error, RealFunctions, SquareRoot};

#[inline]
fn check_hd<F: Float>(value: HyperDual<F>) -> Result<HyperDual<F>, Error> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::NonFinite)
    }
}

macro_rules! impl_checked_hyper_dual {
    ($scalar:ty) => {
        impl CheckedBranch for HyperDual<$scalar> {
            fn try_abs(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if self.value == 0.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_hd(self.abs())
            }

            fn try_min(self, other: Self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                let _ = check_hd(other)?;

                if self.value == other.value {
                    return Err(Error::Nondifferentiable);
                }

                Ok(if self.value < other.value {
                    self
                } else {
                    other
                })
            }

            fn try_max(self, other: Self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                let _ = check_hd(other)?;

                if self.value == other.value {
                    return Err(Error::Nondifferentiable);
                }

                Ok(if self.value > other.value {
                    self
                } else {
                    other
                })
            }

            fn try_clamp(self, lower: Self, upper: Self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                let _ = check_hd(lower)?;
                let _ = check_hd(upper)?;

                if lower.value > upper.value {
                    return Err(Error::OutsideDomain);
                }

                if lower.value == upper.value
                    || self.value == lower.value
                    || self.value == upper.value
                {
                    return Err(Error::Nondifferentiable);
                }

                Ok(if self.value < lower.value {
                    lower
                } else if self.value > upper.value {
                    upper
                } else {
                    self
                })
            }
        }

        impl SquareRoot for HyperDual<$scalar> {
            type Output = Self;

            fn try_sqrt(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if self.value < 0.0 {
                    return Err(Error::OutsideDomain);
                }

                if self.value == 0.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_hd(self.sqrt())
            }
        }

        impl RealFunctions for HyperDual<$scalar> {
            fn try_exp(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.exp())
            }

            fn try_exp2(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.exp2())
            }

            fn try_exp_m1(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.exp_m1())
            }

            fn try_ln(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if self.value <= 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_hd(self.ln())
            }

            fn try_ln_1p(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if self.value <= -1.0 {
                    return Err(Error::OutsideDomain);
                }

                check_hd(self.ln_1p())
            }

            fn try_log2(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if self.value <= 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_hd(self.log2())
            }

            fn try_log10(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if self.value <= 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_hd(self.log10())
            }

            fn try_cbrt(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if self.value == 0.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_hd(self.cbrt())
            }

            fn try_powi(self, exponent: i32) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if exponent < 0 && self.value == 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_hd(self.powi(exponent))
            }

            fn try_powf(self, exponent: Self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                let _ = check_hd(exponent)?;

                if self.value < 0.0 || (self.value == 0.0 && exponent.value < 0.0) {
                    return Err(Error::OutsideDomain);
                }

                if self.value == 0.0 {
                    let const_exp =
                        exponent.eps1 == 0.0 && exponent.eps2 == 0.0 && exponent.eps12 == 0.0;

                    if !const_exp
                        || (exponent.value < 2.0 && exponent.value != 0.0 && exponent.value != 1.0)
                    {
                        return Err(Error::Nondifferentiable);
                    }
                }

                check_hd(self.powf(exponent))
            }

            fn try_sin(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.sin())
            }

            fn try_cos(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.cos())
            }

            fn try_tan(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if Elementary::cos(self.value) == 0.0 {
                    return Err(Error::OutsideDomain);
                }

                check_hd(self.tan())
            }

            fn try_asin(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                let mag = Magnitude::abs(self.value);

                if mag > 1.0 {
                    return Err(Error::OutsideDomain);
                }

                if mag == 1.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_hd(self.asin())
            }

            fn try_acos(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                let mag = Magnitude::abs(self.value);

                if mag > 1.0 {
                    return Err(Error::OutsideDomain);
                }

                if mag == 1.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_hd(self.acos())
            }

            fn try_atan(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.atan())
            }

            fn try_sinh(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.sinh())
            }

            fn try_cosh(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.cosh())
            }

            fn try_tanh(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.tanh())
            }

            fn try_asinh(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;
                check_hd(self.asinh())
            }

            fn try_acosh(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if self.value < 1.0 {
                    return Err(Error::OutsideDomain);
                }

                if self.value == 1.0 {
                    return Err(Error::Nondifferentiable);
                }

                check_hd(self.acosh())
            }

            fn try_atanh(self) -> Result<Self, Error> {
                let _ = check_hd(self)?;

                if Magnitude::abs(self.value) >= 1.0 {
                    return Err(Error::OutsideDomain);
                }

                check_hd(self.atanh())
            }
        }
    };
}

impl_checked_hyper_dual!(f32);
impl_checked_hyper_dual!(f64);
