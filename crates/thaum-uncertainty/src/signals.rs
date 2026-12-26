//! First-order uncertainty propagation for logarithmic signal levels and ratios
//! (`thaum-signals` [`Decibel`], [`Dbm`], [`Dbw`], and [`Dbv`]).

use std::f64::consts::LN_10;
use std::ops::{Add, Sub};

use thaum::f64::{Power, Ratio, Voltage, volt, watt};
use thaum::{Coordinate, Number};
use thaum_signals::{Dbm, Dbv, Dbw, Decibel};

use crate::Uncertain;

const TEN_OVER_LN_10: f64 = 10.0 / LN_10;
const TWENTY_OVER_LN_10: f64 = 20.0 / LN_10;
const LN_10_OVER_10: f64 = LN_10 / 10.0;
const LN_10_OVER_20: f64 = LN_10 / 20.0;

impl Uncertain<Power> {
    /// Convert a linear uncertain [`Power`] to an absolute power level in [`Dbm`]
    /// (`10 * log10(P / 1 mW)`), propagating sensitivity `∂L/∂P = 10 / (P ln 10)`.
    #[must_use]
    #[inline]
    pub fn to_dbm(&self) -> Uncertain<Dbm> {
        let p_si = self.nominal.in_unit(watt);
        let deriv = if p_si > 0.0 {
            TEN_OVER_LN_10 / p_si
        } else {
            f64::NAN
        };

        Uncertain {
            nominal: Dbm::from_power(self.nominal),
            sensitivities: self.sensitivities.scaled(deriv),
        }
    }

    /// Convert a linear uncertain [`Power`] to an absolute power level in [`Dbw`]
    /// (`10 * log10(P / 1 W)`), propagating sensitivity `∂L/∂P = 10 / (P ln 10)`.
    #[must_use]
    #[inline]
    pub fn to_dbw(&self) -> Uncertain<Dbw> {
        let p_si = self.nominal.in_unit(watt);
        let deriv = if p_si > 0.0 {
            TEN_OVER_LN_10 / p_si
        } else {
            f64::NAN
        };

        Uncertain {
            nominal: Dbw::from_power(self.nominal),
            sensitivities: self.sensitivities.scaled(deriv),
        }
    }
}

impl Uncertain<Dbm> {
    /// Convert an uncertain [`Dbm`] power level to a linear physical [`Power`]
    /// (`10^(-3) * 10^(L / 10) W`), propagating sensitivity `∂P/∂L = P ln(10) / 10`.
    #[must_use]
    #[inline]
    pub fn to_power(&self) -> Uncertain<Power> {
        let nominal = self.nominal.to_power();
        let p_si = nominal.in_unit(watt);
        let deriv = p_si * LN_10_OVER_10;

        Uncertain {
            nominal,
            sensitivities: self.sensitivities.scaled(deriv),
        }
    }

    /// Convert an uncertain [`Dbm`] level to [`Dbw`] (`0 dBm = -30 dBW`),
    /// preserving all sensitivities identically.
    #[must_use]
    #[inline]
    pub fn to_dbw(&self) -> Uncertain<Dbw> {
        Uncertain {
            nominal: self.nominal.to_dbw(),
            sensitivities: self.sensitivities.clone(),
        }
    }
}

impl Uncertain<Dbw> {
    /// Convert an uncertain [`Dbw`] power level to a linear physical [`Power`]
    /// (`10^(L / 10) W`), propagating sensitivity `∂P/∂L = P ln(10) / 10`.
    #[must_use]
    #[inline]
    pub fn to_power(&self) -> Uncertain<Power> {
        let nominal = self.nominal.to_power();
        let p_si = nominal.in_unit(watt);
        let deriv = p_si * LN_10_OVER_10;

        Uncertain {
            nominal,
            sensitivities: self.sensitivities.scaled(deriv),
        }
    }

    /// Convert an uncertain [`Dbw`] level to [`Dbm`] (`0 dBW = 30 dBm`),
    /// preserving all sensitivities identically.
    #[must_use]
    #[inline]
    pub fn to_dbm(&self) -> Uncertain<Dbm> {
        Uncertain {
            nominal: self.nominal.to_dbm(),
            sensitivities: self.sensitivities.clone(),
        }
    }
}

impl Uncertain<Voltage> {
    /// Convert an uncertain RMS [`Voltage`] to [`Dbv`] (`20 * log10(|V| / 1 V)`),
    /// propagating sensitivity `∂L/∂V = 20 / (V ln 10)`.
    #[must_use]
    #[inline]
    pub fn to_dbv(&self) -> Uncertain<Dbv> {
        let v_si = self.nominal.in_unit(volt);
        let deriv = if v_si != 0.0 && v_si.is_finite() {
            TWENTY_OVER_LN_10 / v_si
        } else {
            f64::NAN
        };

        Uncertain {
            nominal: Dbv::from_voltage(self.nominal),
            sensitivities: self.sensitivities.scaled(deriv),
        }
    }
}

impl Uncertain<Dbv> {
    /// Convert an uncertain [`Dbv`] level to an RMS [`Voltage`] (`10^(L / 20) V`),
    /// propagating sensitivity `∂V/∂L = V ln(10) / 20`.
    #[must_use]
    #[inline]
    pub fn to_voltage(&self) -> Uncertain<Voltage> {
        let nominal = self.nominal.to_voltage();
        let v_si = nominal.in_unit(volt);
        let deriv = v_si * LN_10_OVER_20;

        Uncertain {
            nominal,
            sensitivities: self.sensitivities.scaled(deriv),
        }
    }
}

macro_rules! impl_ratio_to_decibel {
    ($ty:ty, $to_f64:expr) => {
        impl Uncertain<$ty> {
            /// Convert a linear uncertain power ratio to [`Decibel`] (`10 * log10(r)`),
            /// propagating sensitivity `∂dB/∂r = 10 / (r ln 10)`.
            #[must_use]
            #[inline]
            pub fn to_decibel_power(&self) -> Uncertain<Decibel> {
                let r: f64 = ($to_f64)(self.nominal);
                let deriv = if r > 0.0 {
                    TEN_OVER_LN_10 / r
                } else {
                    f64::NAN
                };

                Uncertain {
                    nominal: Decibel::from_power_ratio(r),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }

            /// Convert a linear uncertain amplitude/voltage/current ratio to [`Decibel`]
            /// (`20 * log10(|r|)`), propagating sensitivity `∂dB/∂r = 20 / (r ln 10)`.
            #[must_use]
            #[inline]
            pub fn to_decibel_amplitude(&self) -> Uncertain<Decibel> {
                let r: f64 = ($to_f64)(self.nominal);
                let deriv = if r != 0.0 && r.is_finite() {
                    TWENTY_OVER_LN_10 / r
                } else {
                    f64::NAN
                };

                Uncertain {
                    nominal: Decibel::from_amplitude_ratio(r),
                    sensitivities: self.sensitivities.scaled(deriv),
                }
            }
        }
    };
}

impl_ratio_to_decibel!(Ratio, |v: Ratio| Coordinate::into_si(v));
impl_ratio_to_decibel!(f64, |v: f64| v);
impl_ratio_to_decibel!(Number<f64>, |v: Number<f64>| v.into_inner());

impl Uncertain<Decibel> {
    /// Convert an uncertain [`Decibel`] gain/loss to a linear power [`Ratio`]
    /// (`10^(dB / 10)`), propagating sensitivity `∂r/∂dB = r ln(10) / 10`.
    #[must_use]
    #[inline]
    pub fn to_power_ratio(&self) -> Uncertain<Ratio> {
        let r = self.nominal.to_power_ratio();
        let deriv = r * LN_10_OVER_10;

        Uncertain {
            nominal: Ratio::from_si(r),
            sensitivities: self.sensitivities.scaled(deriv),
        }
    }

    /// Convert an uncertain [`Decibel`] gain/loss to a linear amplitude [`Ratio`]
    /// (`10^(dB / 20)`), propagating sensitivity `∂r/∂dB = r ln(10) / 20`.
    #[must_use]
    #[inline]
    pub fn to_amplitude_ratio(&self) -> Uncertain<Ratio> {
        let r = self.nominal.to_amplitude_ratio();
        let deriv = r * LN_10_OVER_20;

        Uncertain {
            nominal: Ratio::from_si(r),
            sensitivities: self.sensitivities.scaled(deriv),
        }
    }
}

// Left-hand deterministic affine operations for referenced logarithmic levels
// (`level + Uncertain<Decibel>`, `level - Uncertain<Decibel>`, `level - Uncertain<Level>`).
macro_rules! impl_left_affine_db_ops {
    ($($level:ty),+ $(,)?) => {
        $(
            impl Add<Uncertain<Decibel>> for $level {
                type Output = Uncertain<$level>;

                #[inline]
                fn add(self, rhs: Uncertain<Decibel>) -> Self::Output {
                    Uncertain {
                        nominal: self + rhs.nominal,
                        sensitivities: rhs.sensitivities,
                    }
                }
            }

            impl Add<&Uncertain<Decibel>> for $level {
                type Output = Uncertain<$level>;

                #[inline]
                fn add(self, rhs: &Uncertain<Decibel>) -> Self::Output {
                    Uncertain {
                        nominal: self + rhs.nominal,
                        sensitivities: rhs.sensitivities.clone(),
                    }
                }
            }

            impl Sub<Uncertain<Decibel>> for $level {
                type Output = Uncertain<$level>;

                #[inline]
                fn sub(self, rhs: Uncertain<Decibel>) -> Self::Output {
                    Uncertain {
                        nominal: self - rhs.nominal,
                        sensitivities: rhs.sensitivities.scaled(-1.0),
                    }
                }
            }

            impl Sub<&Uncertain<Decibel>> for $level {
                type Output = Uncertain<$level>;

                #[inline]
                fn sub(self, rhs: &Uncertain<Decibel>) -> Self::Output {
                    Uncertain {
                        nominal: self - rhs.nominal,
                        sensitivities: rhs.sensitivities.scaled(-1.0),
                    }
                }
            }

            impl Sub<Uncertain<$level>> for $level {
                type Output = Uncertain<Decibel>;

                #[inline]
                fn sub(self, rhs: Uncertain<$level>) -> Self::Output {
                    Uncertain {
                        nominal: self - rhs.nominal,
                        sensitivities: rhs.sensitivities.scaled(-1.0),
                    }
                }
            }

            impl Sub<&Uncertain<$level>> for $level {
                type Output = Uncertain<Decibel>;

                #[inline]
                fn sub(self, rhs: &Uncertain<$level>) -> Self::Output {
                    Uncertain {
                        nominal: self - rhs.nominal,
                        sensitivities: rhs.sensitivities.scaled(-1.0),
                    }
                }
            }
        )+
    };
}

impl_left_affine_db_ops!(Dbm, Dbw, Dbv);
