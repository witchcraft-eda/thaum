use super::*;
use thaum::f64::{Angle, Time, radian, second};

impl Decibel {
    /// Construct from a linear amplitude/voltage/current ratio: `20 * log10(|ratio|)`.
    #[inline]
    pub fn from_amplitude_ratio(ratio: f64) -> Self {
        Self(20.0 * Elementary::log10(ratio.abs()))
    }

    /// Checked amplitude ratio conversion rejecting non-positive or non-finite inputs.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `ratio` is not finite and strictly positive,
    /// or [`LogError::Overflow`] if the result is not finite.
    #[inline]
    pub fn try_from_amplitude_ratio(ratio: f64) -> Result<Self, LogError> {
        checked_log10_scaled(20.0, ratio).map(Self)
    }

    /// Construct from a linear power ratio: `10 * log10(ratio)`.
    #[inline]
    pub fn from_power_ratio(ratio: f64) -> Self {
        Self(10.0 * Elementary::log10(ratio))
    }

    /// Checked power ratio conversion rejecting non-positive or non-finite inputs.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `ratio` is not finite and strictly positive,
    /// or [`LogError::Overflow`] if the result is not finite.
    #[inline]
    pub fn try_from_power_ratio(ratio: f64) -> Result<Self, LogError> {
        checked_log10_scaled(10.0, ratio).map(Self)
    }

    /// Convert back to a linear amplitude ratio: `10^(dB / 20)`.
    #[inline]
    pub fn to_amplitude_ratio(self) -> f64 {
        Elementary::powf(10.0_f64, self.0 / 20.0)
    }

    /// Checked conversion to a finite, non-underflowing linear amplitude ratio.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`]
    /// if the linear ratio overflows or underflows to zero.
    #[inline]
    pub fn try_to_amplitude_ratio(self) -> Result<f64, LogError> {
        checked_pow10(self.0 / 20.0)
    }

    /// Convert back to a linear power ratio: `10^(dB / 10)`.
    #[inline]
    pub fn to_power_ratio(self) -> f64 {
        Elementary::powf(10.0_f64, self.0 / 10.0)
    }

    /// Checked conversion to a finite, non-underflowing linear power ratio.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`]
    /// if the linear ratio overflows or underflows to zero.
    #[inline]
    pub fn try_to_power_ratio(self) -> Result<f64, LogError> {
        checked_pow10(self.0 / 10.0)
    }

    /// Convert from [`Neper`] (`1 Np = 20 / ln(10) dB`).
    #[inline]
    pub fn from_neper(np: Neper) -> Self {
        Self(np.0 * DB_PER_NEPER)
    }

    /// Convert to [`Neper`].
    #[inline]
    pub fn to_neper(self) -> Neper {
        Neper(self.0 / DB_PER_NEPER)
    }

    /// Magnitude in decibels of a complex transfer/reflection coefficient (`20 * log10(|z|)`).
    #[cfg(feature = "linear")]
    #[inline]
    pub fn from_complex_amplitude(z: thaum::Complex<f64>) -> Self {
        Self(20.0 * Elementary::log10(z.norm()))
    }

    /// Checked magnitude in decibels of a nonzero finite complex amplitude.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if either component of `z` is not finite,
    /// [`LogError::NonPositiveInput`] if `|z|` is zero or overflows to infinity,
    /// or [`LogError::Overflow`] if the resulting decibel value is not finite.
    #[cfg(feature = "linear")]
    #[inline]
    pub fn try_from_complex_amplitude(z: thaum::Complex<f64>) -> Result<Self, LogError> {
        if !z.re.is_finite() || !z.im.is_finite() {
            return Err(LogError::NonFinite);
        }
        Self::try_from_amplitude_ratio(z.norm())
    }
}

impl Dbm {
    /// Convert a physical [`Power`] to `dBm`: `10 * log10(P / 1 mW)`.
    #[inline]
    pub fn from_power(power: Power) -> Self {
        Self(10.0 * Elementary::log10(power.in_unit(watt)) + 30.0)
    }

    /// Checked conversion from a finite positive [`Power`] to `dBm`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `power` is not finite and strictly positive,
    /// or [`LogError::Overflow`] if the result is not finite.
    #[inline]
    pub fn try_from_power(power: Power) -> Result<Self, LogError> {
        let p = power.in_unit(watt);
        let dbw = checked_log10_scaled(10.0, p)?;
        let out = dbw + 30.0;
        out.is_finite()
            .then_some(Self(out))
            .ok_or(LogError::Overflow)
    }

    /// Convert `dBm` to a physical [`Power`]: `10^(dBm / 10) * 1 mW`.
    #[inline]
    pub fn to_power(self) -> Power {
        Elementary::powf(10.0_f64, (self.0 - 30.0) / 10.0) * watt
    }

    /// Checked conversion from `dBm` to a finite, nonzero [`Power`].
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`]
    /// if the resulting power overflows or underflows to zero.
    #[inline]
    pub fn try_to_power(self) -> Result<Power, LogError> {
        checked_pow10((self.0 - 30.0) / 10.0).map(|w| w * watt)
    }

    /// Convert from [`Dbw`] (`0 dBW = 30 dBm`).
    #[inline]
    pub fn from_dbw(dbw: Dbw) -> Self {
        Self(dbw.0 + 30.0)
    }

    /// Convert to [`Dbw`] (`0 dBm = -30 dBW`).
    #[inline]
    pub fn to_dbw(self) -> Dbw {
        Dbw(self.0 - 30.0)
    }

    /// Convert an RMS [`Voltage`] across `impedance` to `dBm` (`P = V_rms² / R`).
    #[inline]
    pub fn from_rms_voltage(v_rms: Voltage, impedance: Resistance) -> Self {
        let v = v_rms.in_unit(volt).abs();
        let r = impedance.in_unit(ohm);
        Self(20.0 * Elementary::log10(v) - 10.0 * Elementary::log10(r) + 30.0)
    }

    /// Checked RMS [`Voltage`] and load [`Resistance`] to `dBm`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::InvalidImpedance`] if `impedance` is not finite and strictly positive,
    /// [`LogError::NonPositiveInput`] if `v_rms` is zero or non-finite, or [`LogError::Overflow`]
    /// if the result is not finite.
    #[inline]
    pub fn try_from_rms_voltage(v_rms: Voltage, impedance: Resistance) -> Result<Self, LogError> {
        let r = impedance.in_unit(ohm);
        if !r.is_finite() || r <= 0.0 {
            return Err(LogError::InvalidImpedance);
        }
        let v = v_rms.in_unit(volt).abs();
        let dbv = checked_log10_scaled(20.0, v)?;
        let out = dbv - 10.0 * Elementary::log10(r) + 30.0;
        out.is_finite()
            .then_some(Self(out))
            .ok_or(LogError::Overflow)
    }

    /// Convert `dBm` into the equivalent RMS [`Voltage`] across `impedance` (`V_rms = √(P R)`).
    #[inline]
    pub fn to_rms_voltage(self, impedance: Resistance) -> Voltage {
        let r = impedance.in_unit(ohm);
        (Elementary::powf(10.0_f64, (self.0 - 30.0) / 20.0) * Elementary::sqrt(r)) * volt
    }

    /// Checked conversion to RMS [`Voltage`] across positive `impedance`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::InvalidImpedance`] if `impedance` is not finite and strictly positive,
    /// [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`] if the
    /// resulting voltage overflows or underflows to zero.
    #[inline]
    pub fn try_to_rms_voltage(self, impedance: Resistance) -> Result<Voltage, LogError> {
        let r = impedance.in_unit(ohm);
        if !r.is_finite() || r <= 0.0 {
            return Err(LogError::InvalidImpedance);
        }
        let root_p = checked_pow10((self.0 - 30.0) / 20.0)?;
        let v = root_p * Elementary::sqrt(r);
        if !v.is_finite() || v == 0.0 {
            return Err(LogError::Overflow);
        }
        Ok(v * volt)
    }

    /// Convert an RMS [`Voltage`] across a standard `50 Ω` load ([`crate::Z0_50_OHM`]) to `dBm`.
    #[inline]
    pub fn from_rms_voltage_50ohm(v_rms: Voltage) -> Self {
        Self::from_rms_voltage(v_rms, crate::Z0_50_OHM)
    }

    /// Checked conversion of an RMS [`Voltage`] across a `50 Ω` load ([`crate::Z0_50_OHM`]) to `dBm`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `v_rms` is zero or non-finite, or
    /// [`LogError::Overflow`] if the result is not finite.
    #[inline]
    pub fn try_from_rms_voltage_50ohm(v_rms: Voltage) -> Result<Self, LogError> {
        Self::try_from_rms_voltage(v_rms, crate::Z0_50_OHM)
    }

    /// Convert `dBm` into the equivalent RMS [`Voltage`] across a `50 Ω` load ([`crate::Z0_50_OHM`]).
    #[inline]
    pub fn to_rms_voltage_50ohm(self) -> Voltage {
        self.to_rms_voltage(crate::Z0_50_OHM)
    }

    /// Checked conversion from `dBm` into RMS [`Voltage`] across a `50 Ω` load ([`crate::Z0_50_OHM`]).
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`]
    /// if the resulting voltage overflows or underflows to zero.
    #[inline]
    pub fn try_to_rms_voltage_50ohm(self) -> Result<Voltage, LogError> {
        self.try_to_rms_voltage(crate::Z0_50_OHM)
    }

    /// Checked conversion from an RMS [`Voltage`] across characteristic impedance `z0` to `dBm`.
    ///
    /// Equivalent to [`Self::try_from_rms_voltage`].
    ///
    /// # Errors
    ///
    /// Returns [`LogError::InvalidImpedance`] if `z0` is not finite and strictly positive,
    /// [`LogError::NonPositiveInput`] if `v_rms` is zero or non-finite, or [`LogError::Overflow`]
    /// if the result is not finite.
    #[inline]
    pub fn from_voltage(v_rms: Voltage, z0: Resistance) -> Result<Self, LogError> {
        Self::try_from_rms_voltage(v_rms, z0)
    }

    /// Checked conversion from `dBm` into the equivalent RMS [`Voltage`] across `z0`.
    ///
    /// Equivalent to [`Self::try_to_rms_voltage`].
    ///
    /// # Errors
    ///
    /// Returns [`LogError::InvalidImpedance`] if `z0` is not finite and strictly positive,
    /// [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`] if the
    /// resulting voltage overflows or underflows to zero.
    #[inline]
    pub fn to_voltage(self, z0: Resistance) -> Result<Voltage, LogError> {
        self.try_to_rms_voltage(z0)
    }

    /// Checked conversion from `dBm` to [`Dbv`] across load `impedance`
    /// (`dBV = dBm + 10 log10(R / 1 Ω) - 30`).
    ///
    /// # Errors
    ///
    /// Returns [`LogError::InvalidImpedance`] if `impedance` is not finite and strictly positive,
    /// [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`] if the
    /// resulting level is not finite.
    #[inline]
    pub fn to_dbv(self, impedance: Resistance) -> Result<Dbv, LogError> {
        let r = impedance.in_unit(ohm);
        if !r.is_finite() || r <= 0.0 {
            return Err(LogError::InvalidImpedance);
        }

        if !self.0.is_finite() {
            return Err(LogError::NonFinite);
        }

        let offset = 10.0 * Elementary::log10(r) - 30.0;
        let out = self.0 + offset;
        out.is_finite()
            .then_some(Dbv(out))
            .ok_or(LogError::Overflow)
    }

    /// Checked conversion from [`Dbv`] to `dBm` across load `impedance`
    /// (`dBm = dBV - 10 log10(R / 1 Ω) + 30`).
    ///
    /// # Errors
    ///
    /// Returns [`LogError::InvalidImpedance`] if `impedance` is not finite and strictly positive,
    /// [`LogError::NonFinite`] if `dbv` is not finite, or [`LogError::Overflow`] if the
    /// resulting level is not finite.
    #[inline]
    pub fn from_dbv(dbv: Dbv, impedance: Resistance) -> Result<Self, LogError> {
        let r = impedance.in_unit(ohm);
        if !r.is_finite() || r <= 0.0 {
            return Err(LogError::InvalidImpedance);
        }

        if !dbv.0.is_finite() {
            return Err(LogError::NonFinite);
        }

        let offset = 10.0 * Elementary::log10(r) - 30.0;
        let out = dbv.0 - offset;
        out.is_finite()
            .then_some(Self(out))
            .ok_or(LogError::Overflow)
    }

    /// Checked conversion from `dBm` to [`Dbuv`] across load `impedance`
    /// (`dBuV = dBm + 10 log10(R / 1 Ω) + 90`).
    ///
    /// # Errors
    ///
    /// Returns [`LogError::InvalidImpedance`] if `impedance` is not finite and strictly positive,
    /// [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`] if the
    /// resulting level is not finite.
    #[inline]
    pub fn to_dbuv(self, impedance: Resistance) -> Result<Dbuv, LogError> {
        let r = impedance.in_unit(ohm);
        if !r.is_finite() || r <= 0.0 {
            return Err(LogError::InvalidImpedance);
        }

        if !self.0.is_finite() {
            return Err(LogError::NonFinite);
        }

        let offset = 10.0 * Elementary::log10(r) + 90.0;
        let out = self.0 + offset;
        out.is_finite()
            .then_some(Dbuv(out))
            .ok_or(LogError::Overflow)
    }

    /// Checked conversion from [`Dbuv`] to `dBm` across load `impedance`
    /// (`dBm = dBuV - 10 log10(R / 1 Ω) - 90`).
    ///
    /// # Errors
    ///
    /// Returns [`LogError::InvalidImpedance`] if `impedance` is not finite and strictly positive,
    /// [`LogError::NonFinite`] if `dbuv` is not finite, or [`LogError::Overflow`] if the
    /// resulting level is not finite.
    #[inline]
    pub fn from_dbuv(dbuv: Dbuv, impedance: Resistance) -> Result<Self, LogError> {
        let r = impedance.in_unit(ohm);
        if !r.is_finite() || r <= 0.0 {
            return Err(LogError::InvalidImpedance);
        }

        if !dbuv.0.is_finite() {
            return Err(LogError::NonFinite);
        }

        let offset = 10.0 * Elementary::log10(r) + 90.0;
        let out = dbuv.0 - offset;
        out.is_finite()
            .then_some(Self(out))
            .ok_or(LogError::Overflow)
    }

    /// Uncorrelated power sum `10 log10(10^(a/10) + 10^(b/10))` without overflow.
    #[inline]
    pub fn power_sum(self, other: Self) -> Self {
        Self(log10_power_sum(self.0, other.0))
    }

    /// Uncorrelated power sum over a slice of `dBm` levels without overflow.
    /// Returns `-∞ dBm` for an empty slice.
    pub fn power_sum_slice(levels: &[Self]) -> Self {
        Self(log10_power_sum_slice(levels, |l| l.0))
    }
}

impl From<Dbw> for Dbm {
    #[inline]
    fn from(value: Dbw) -> Self {
        Self::from_dbw(value)
    }
}

impl From<Dbm> for Dbw {
    #[inline]
    fn from(value: Dbm) -> Self {
        value.to_dbw()
    }
}

impl Dbw {
    /// Convert a physical [`Power`] to `dBW`: `10 * log10(P / 1 W)`.
    #[inline]
    pub fn from_power(power: Power) -> Self {
        Self(10.0 * Elementary::log10(power.in_unit(watt)))
    }

    /// Checked conversion from a finite positive [`Power`] to `dBW`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `power` is not finite and strictly positive,
    /// or [`LogError::Overflow`] if the result is not finite.
    #[inline]
    pub fn try_from_power(power: Power) -> Result<Self, LogError> {
        checked_log10_scaled(10.0, power.in_unit(watt)).map(Self)
    }

    /// Convert `dBW` to a physical [`Power`]: `10^(dBW / 10) * 1 W`.
    #[inline]
    pub fn to_power(self) -> Power {
        Elementary::powf(10.0_f64, self.0 / 10.0) * watt
    }

    /// Checked conversion from `dBW` to a finite, nonzero [`Power`].
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`]
    /// if the resulting power overflows or underflows to zero.
    #[inline]
    pub fn try_to_power(self) -> Result<Power, LogError> {
        checked_pow10(self.0 / 10.0).map(|w| w * watt)
    }

    /// Convert from [`Dbm`] (`0 dBm = -30 dBW`).
    #[inline]
    pub fn from_dbm(dbm: Dbm) -> Self {
        dbm.to_dbw()
    }

    /// Convert to [`Dbm`] (`0 dBW = 30 dBm`).
    #[inline]
    pub fn to_dbm(self) -> Dbm {
        Dbm::from_dbw(self)
    }

    /// Uncorrelated power sum `10 log10(10^(a/10) + 10^(b/10))` without overflow.
    #[inline]
    pub fn power_sum(self, other: Self) -> Self {
        Self(log10_power_sum(self.0, other.0))
    }
}

impl Dbv {
    /// Convert an RMS [`Voltage`] to `dBV`: `20 * log10(|V| / 1 V)`.
    #[inline]
    pub fn from_voltage(v: Voltage) -> Self {
        Self(20.0 * Elementary::log10(v.in_unit(volt).abs()))
    }

    /// Checked conversion from a finite nonzero [`Voltage`] to `dBV`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `v` is zero or non-finite,
    /// or [`LogError::Overflow`] if the result is not finite.
    #[inline]
    pub fn try_from_voltage(v: Voltage) -> Result<Self, LogError> {
        checked_log10_scaled(20.0, v.in_unit(volt).abs()).map(Self)
    }

    /// Convert `dBV` to an RMS [`Voltage`]: `10^(dBV / 20) * 1 V`.
    #[inline]
    pub fn to_voltage(self) -> Voltage {
        Elementary::powf(10.0_f64, self.0 / 20.0) * volt
    }

    /// Checked conversion from `dBV` to a finite nonzero [`Voltage`].
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`]
    /// if the resulting voltage overflows or underflows to zero.
    #[inline]
    pub fn try_to_voltage(self) -> Result<Voltage, LogError> {
        checked_pow10(self.0 / 20.0).map(|v| v * volt)
    }

    /// Convert from [`Dbuv`] (`0 dBuV = -120 dBV`).
    #[inline]
    pub fn from_dbuv(dbuv: Dbuv) -> Self {
        Self(dbuv.0 - 120.0)
    }

    /// Convert to [`Dbuv`] (`0 dBV = 120 dBuV`).
    #[inline]
    pub fn to_dbuv(self) -> Dbuv {
        Dbuv(self.0 + 120.0)
    }

    /// Convert from [`Dbu`] (`0 dBu ≈ -2.2185 dBV`).
    #[inline]
    pub fn from_dbu(dbu: Dbu) -> Self {
        Self(dbu.0 + 20.0 * Elementary::log10(DBU_REF_VOLT))
    }

    /// Convert to [`Dbu`] (`0 dBV ≈ +2.2185 dBu`).
    #[inline]
    pub fn to_dbu(self) -> Dbu {
        Dbu(self.0 - 20.0 * Elementary::log10(DBU_REF_VOLT))
    }

    /// Convert `dBV` across `impedance` into `dBm`.
    #[inline]
    pub fn to_dbm(self, impedance: Resistance) -> Dbm {
        Dbm(self.0 - 10.0 * Elementary::log10(impedance.in_unit(ohm)) + 30.0)
    }

    /// Convert `dBm` across `impedance` into `dBV`.
    #[inline]
    pub fn from_dbm(dbm: Dbm, impedance: Resistance) -> Self {
        Self(dbm.0 + 10.0 * Elementary::log10(impedance.in_unit(ohm)) - 30.0)
    }

    /// Magnitude in `dBV` of a complex phasor [`Voltage`].
    #[cfg(feature = "linear")]
    #[inline]
    pub fn from_complex_voltage(z: thaum::Complex<Voltage>) -> Self {
        let mag = broomstick_core::Float::hypot(z.re.in_unit(volt), z.im.in_unit(volt));
        Self(20.0 * Elementary::log10(mag))
    }
}

impl From<Dbuv> for Dbv {
    #[inline]
    fn from(value: Dbuv) -> Self {
        Self::from_dbuv(value)
    }
}

impl From<Dbv> for Dbuv {
    #[inline]
    fn from(value: Dbv) -> Self {
        value.to_dbuv()
    }
}

impl From<Dbu> for Dbv {
    #[inline]
    fn from(value: Dbu) -> Self {
        Self::from_dbu(value)
    }
}

impl From<Dbv> for Dbu {
    #[inline]
    fn from(value: Dbv) -> Self {
        value.to_dbu()
    }
}

impl Dbuv {
    /// Convert an RMS [`Voltage`] to `dBuV`: `20 * log10(|V| / 1 µV)`.
    #[inline]
    pub fn from_voltage(v: Voltage) -> Self {
        Self(20.0 * Elementary::log10(v.in_unit(volt).abs()) + 120.0)
    }

    /// Checked conversion from a finite nonzero [`Voltage`] to `dBuV`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `v` is zero or non-finite,
    /// or [`LogError::Overflow`] if the result is not finite.
    #[inline]
    pub fn try_from_voltage(v: Voltage) -> Result<Self, LogError> {
        Dbv::try_from_voltage(v).map(Dbv::to_dbuv)
    }

    /// Convert `dBuV` to an RMS [`Voltage`]: `10^((dBuV - 120) / 20) * 1 V`.
    #[inline]
    pub fn to_voltage(self) -> Voltage {
        Elementary::powf(10.0_f64, (self.0 - 120.0) / 20.0) * volt
    }

    /// Checked conversion from `dBuV` to a finite nonzero [`Voltage`].
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`]
    /// if the resulting voltage overflows or underflows to zero.
    #[inline]
    pub fn try_to_voltage(self) -> Result<Voltage, LogError> {
        checked_pow10((self.0 - 120.0) / 20.0).map(|v| v * volt)
    }

    /// Convert from [`Dbv`] (`0 dBV = 120 dBuV`).
    #[inline]
    pub fn from_dbv(dbv: Dbv) -> Self {
        dbv.to_dbuv()
    }

    /// Convert to [`Dbv`] (`0 dBuV = -120 dBV`).
    #[inline]
    pub fn to_dbv(self) -> Dbv {
        Dbv::from_dbuv(self)
    }
}

impl Dbu {
    /// Convert an RMS [`Voltage`] to `dBu`: `20 * log10(|V| / √0.6 V)`.
    #[inline]
    pub fn from_voltage(v: Voltage) -> Self {
        Self(20.0 * Elementary::log10(v.in_unit(volt).abs() / DBU_REF_VOLT))
    }

    /// Checked conversion from a finite nonzero [`Voltage`] to `dBu`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `v` is zero, non-finite, or overflows
    /// when scaled by the `dBu` reference voltage, or [`LogError::Overflow`] if the
    /// result is not finite.
    #[inline]
    pub fn try_from_voltage(v: Voltage) -> Result<Self, LogError> {
        checked_log10_scaled(20.0, v.in_unit(volt).abs() / DBU_REF_VOLT).map(Self)
    }

    /// Convert `dBu` to an RMS [`Voltage`].
    #[inline]
    pub fn to_voltage(self) -> Voltage {
        (Elementary::powf(10.0_f64, self.0 / 20.0) * DBU_REF_VOLT) * volt
    }

    /// Checked conversion from `dBu` to a finite nonzero [`Voltage`].
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`]
    /// if the resulting voltage overflows or underflows to zero.
    #[inline]
    pub fn try_to_voltage(self) -> Result<Voltage, LogError> {
        let v = checked_pow10(self.0 / 20.0)? * DBU_REF_VOLT;
        if !v.is_finite() || v == 0.0 {
            return Err(LogError::Overflow);
        }
        Ok(v * volt)
    }

    /// Convert from [`Dbv`].
    #[inline]
    pub fn from_dbv(dbv: Dbv) -> Self {
        dbv.to_dbu()
    }

    /// Convert to [`Dbv`].
    #[inline]
    pub fn to_dbv(self) -> Dbv {
        Dbv::from_dbu(self)
    }
}

impl Dbfs {
    /// Construct from a linear full-scale amplitude ratio: `20 * log10(|ratio|)`.
    #[inline]
    pub fn from_amplitude_ratio(ratio: f64) -> Self {
        Self(20.0 * Elementary::log10(ratio.abs()))
    }

    /// Checked conversion from a linear full-scale amplitude ratio to `dBFS`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `ratio` is not finite and strictly positive,
    /// or [`LogError::Overflow`] if the result is not finite.
    #[inline]
    pub fn try_from_amplitude_ratio(ratio: f64) -> Result<Self, LogError> {
        checked_log10_scaled(20.0, ratio).map(Self)
    }

    /// Construct from a linear full-scale power ratio: `10 * log10(ratio)`.
    #[inline]
    pub fn from_power_ratio(ratio: f64) -> Self {
        Self(10.0 * Elementary::log10(ratio))
    }

    /// Checked conversion from a linear full-scale power ratio to `dBFS`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `ratio` is not finite and strictly positive,
    /// or [`LogError::Overflow`] if the result is not finite.
    #[inline]
    pub fn try_from_power_ratio(ratio: f64) -> Result<Self, LogError> {
        checked_log10_scaled(10.0, ratio).map(Self)
    }

    /// Convert back to a linear full-scale amplitude ratio: `10^(dBFS / 20)`.
    #[inline]
    pub fn to_amplitude_ratio(self) -> f64 {
        Elementary::powf(10.0_f64, self.0 / 20.0)
    }

    /// Checked conversion to a finite, non-underflowing linear full-scale amplitude ratio.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`]
    /// if the linear ratio overflows or underflows to zero.
    #[inline]
    pub fn try_to_amplitude_ratio(self) -> Result<f64, LogError> {
        checked_pow10(self.0 / 20.0)
    }

    /// Convert back to a linear full-scale power ratio: `10^(dBFS / 10)`.
    #[inline]
    pub fn to_power_ratio(self) -> f64 {
        Elementary::powf(10.0_f64, self.0 / 10.0)
    }

    /// Checked conversion to a finite, non-underflowing linear full-scale power ratio.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`]
    /// if the linear ratio overflows or underflows to zero.
    #[inline]
    pub fn try_to_power_ratio(self) -> Result<f64, LogError> {
        checked_pow10(self.0 / 10.0)
    }

    /// Return the absolute value of `self`.
    #[inline]
    pub fn abs(self) -> Self {
        Self(self.0.abs())
    }
}

impl DbOhm {
    /// Convert a [`Resistance`] (or transimpedance magnitude) to `dBΩ`: `20 * log10(|R| / 1 Ω)`.
    #[inline]
    pub fn from_resistance(r: Resistance) -> Self {
        Self(20.0 * Elementary::log10(r.in_unit(ohm).abs()))
    }

    /// Checked conversion from a finite positive [`Resistance`] to `dBΩ`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `r` is not finite and strictly positive,
    /// or [`LogError::Overflow`] if the result is not finite.
    #[inline]
    pub fn try_from_resistance(r: Resistance) -> Result<Self, LogError> {
        checked_log10_scaled(20.0, r.in_unit(ohm)).map(Self)
    }

    /// Convert `dBΩ` to [`Resistance`]: `10^(dBΩ / 20) * 1 Ω`.
    #[inline]
    pub fn to_resistance(self) -> Resistance {
        Elementary::powf(10.0_f64, self.0 / 20.0) * ohm
    }

    /// Checked conversion from `dBΩ` to a finite nonzero [`Resistance`].
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`]
    /// if the resulting resistance overflows or underflows to zero.
    #[inline]
    pub fn try_to_resistance(self) -> Result<Resistance, LogError> {
        checked_pow10(self.0 / 20.0).map(|r| r * ohm)
    }

    /// Magnitude in `dBΩ` of a complex impedance.
    #[cfg(feature = "linear")]
    #[inline]
    pub fn from_complex_impedance(z: thaum::Complex<Resistance>) -> Self {
        let mag = broomstick_core::Float::hypot(z.re.in_unit(ohm), z.im.in_unit(ohm));
        Self(20.0 * Elementary::log10(mag))
    }
}

impl Dbc {
    /// Construct from a linear amplitude ratio relative to carrier: `20 * log10(|V_spur / V_carrier|)`.
    #[inline]
    pub fn from_amplitude_ratio(ratio: f64) -> Self {
        Self(20.0 * Elementary::log10(ratio.abs()))
    }

    /// Checked conversion from a linear carrier-relative amplitude ratio to `dBc`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `ratio` is not finite and strictly positive,
    /// or [`LogError::Overflow`] if the result is not finite.
    #[inline]
    pub fn try_from_amplitude_ratio(ratio: f64) -> Result<Self, LogError> {
        checked_log10_scaled(20.0, ratio).map(Self)
    }

    /// Construct from a linear power ratio relative to carrier: `10 * log10(P_spur / P_carrier)`.
    #[inline]
    pub fn from_power_ratio(ratio: f64) -> Self {
        Self(10.0 * Elementary::log10(ratio))
    }

    /// Checked conversion from a linear carrier-relative power ratio to `dBc`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `ratio` is not finite and strictly positive,
    /// or [`LogError::Overflow`] if the result is not finite.
    #[inline]
    pub fn try_from_power_ratio(ratio: f64) -> Result<Self, LogError> {
        checked_log10_scaled(10.0, ratio).map(Self)
    }

    /// Convert back to a linear amplitude ratio relative to carrier: `10^(dBc / 20)`.
    #[inline]
    pub fn to_amplitude_ratio(self) -> f64 {
        Elementary::powf(10.0_f64, self.0 / 20.0)
    }

    /// Checked conversion to a finite, non-underflowing carrier-relative amplitude ratio.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`]
    /// if the linear ratio overflows or underflows to zero.
    #[inline]
    pub fn try_to_amplitude_ratio(self) -> Result<f64, LogError> {
        checked_pow10(self.0 / 20.0)
    }

    /// Convert back to a linear power ratio relative to carrier: `10^(dBc / 10)`.
    #[inline]
    pub fn to_power_ratio(self) -> f64 {
        Elementary::powf(10.0_f64, self.0 / 10.0)
    }

    /// Checked conversion to a finite, non-underflowing carrier-relative power ratio.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`]
    /// if the linear ratio overflows or underflows to zero.
    #[inline]
    pub fn try_to_power_ratio(self) -> Result<f64, LogError> {
        checked_pow10(self.0 / 10.0)
    }

    /// Return the absolute value of `self`.
    #[inline]
    pub fn abs(self) -> Self {
        Self(self.0.abs())
    }
}

impl DbcPerHz {
    /// Construct from a linear SSB noise-to-carrier power density (1/Hz): `10 * log10(L_lin)`.
    #[inline]
    pub fn from_power_ratio_per_hz(ratio_per_hz: f64) -> Self {
        Self(10.0 * Elementary::log10(ratio_per_hz))
    }

    /// Checked conversion from a linear SSB noise-to-carrier power density (`1/Hz`) to `dBc/Hz`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `ratio_per_hz` is not finite and strictly positive,
    /// or [`LogError::Overflow`] if the result is not finite.
    #[inline]
    pub fn try_from_power_ratio_per_hz(ratio_per_hz: f64) -> Result<Self, LogError> {
        checked_log10_scaled(10.0, ratio_per_hz).map(Self)
    }

    /// Convert back to a linear SSB noise-to-carrier power density (1/Hz): `10^(L / 10)`.
    #[inline]
    pub fn to_power_ratio_per_hz(self) -> f64 {
        Elementary::powf(10.0_f64, self.0 / 10.0)
    }

    /// Checked conversion to a finite, non-underflowing linear SSB noise-to-carrier power density (`1/Hz`).
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`]
    /// if the linear density overflows or underflows to zero.
    #[inline]
    pub fn try_to_power_ratio_per_hz(self) -> Result<f64, LogError> {
        checked_pow10(self.0 / 10.0)
    }

    /// Integrate a flat single-sideband phase noise density `L(f)` over `bandwidth` into
    /// RMS integrated phase jitter `σ_φ = √(2 · 10^(L / 10) · Δf)` in radians.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, [`LogError::NonPositiveInput`]
    /// if `bandwidth` is not finite and strictly positive, or [`LogError::Overflow`] if the
    /// resulting phase jitter overflows or underflows to zero.
    #[inline]
    pub fn integrated_rms_jitter_phase(self, bandwidth: Frequency) -> Result<Angle, LogError> {
        if !self.0.is_finite() {
            return Err(LogError::NonFinite);
        }

        let bw_hz = bandwidth.in_unit(hertz);
        if !bw_hz.is_finite() || bw_hz <= 0.0 {
            return Err(LogError::NonPositiveInput);
        }

        let amp_per_rthz = checked_pow10(self.0 / 20.0)?;
        let sigma_rad = amp_per_rthz * core::f64::consts::SQRT_2 * Elementary::sqrt(bw_hz);
        if !sigma_rad.is_finite() || sigma_rad == 0.0 {
            return Err(LogError::Overflow);
        }

        Ok(sigma_rad * radian)
    }

    /// Integrate a flat single-sideband phase noise density `L(f)` over `bandwidth` at
    /// `carrier` frequency into RMS timing jitter `σ_t = σ_φ / (2π f₀)`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, [`LogError::NonPositiveInput`]
    /// if `bandwidth` or `carrier` is not finite and strictly positive, or
    /// [`LogError::Overflow`] if the resulting timing jitter overflows or underflows to zero.
    #[inline]
    pub fn integrated_rms_time_jitter(
        self,
        bandwidth: Frequency,
        carrier: Frequency,
    ) -> Result<Time, LogError> {
        let phase = self.integrated_rms_jitter_phase(bandwidth)?;

        let carrier_hz = carrier.in_unit(hertz);
        if !carrier_hz.is_finite() || carrier_hz <= 0.0 {
            return Err(LogError::NonPositiveInput);
        }

        let sigma_s = (phase.in_unit(radian) / core::f64::consts::TAU) / carrier_hz;
        if !sigma_s.is_finite() || sigma_s == 0.0 {
            return Err(LogError::Overflow);
        }

        Ok(sigma_s * second)
    }
}

impl DbmPerHz {
    /// Construct from linear power spectral density in `W/Hz`: `10 * log10(S_W_per_Hz) + 30`.
    #[inline]
    pub fn from_w_per_hz(w_per_hz: f64) -> Self {
        Self(10.0 * Elementary::log10(w_per_hz) + 30.0)
    }

    /// Checked conversion from linear power spectral density in `W/Hz` to `dBm/Hz`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `w_per_hz` is not finite and strictly positive,
    /// or [`LogError::Overflow`] if the result is not finite.
    #[inline]
    pub fn try_from_w_per_hz(w_per_hz: f64) -> Result<Self, LogError> {
        let out = checked_log10_scaled(10.0, w_per_hz)? + 30.0;
        out.is_finite()
            .then_some(Self(out))
            .ok_or(LogError::Overflow)
    }

    /// Convert to linear power spectral density in `W/Hz`.
    #[inline]
    pub fn to_w_per_hz(self) -> f64 {
        Elementary::powf(10.0_f64, (self.0 - 30.0) / 10.0)
    }

    /// Checked conversion to a finite, non-underflowing linear power spectral density in `W/Hz`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, or [`LogError::Overflow`]
    /// if the linear density overflows or underflows to zero.
    #[inline]
    pub fn try_to_w_per_hz(self) -> Result<f64, LogError> {
        checked_pow10((self.0 - 30.0) / 10.0)
    }

    /// Integrate a flat PSD over equivalent noise bandwidth `B`: `PSD + 10 * log10(B)`.
    #[inline]
    pub fn integrated_power(self, bandwidth: Frequency) -> Dbm {
        Dbm(self.0 + 10.0 * Elementary::log10(bandwidth.in_unit(hertz)))
    }

    /// Checked integration of a flat PSD over positive bandwidth `B`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonFinite`] if `self` is not finite, [`LogError::NonPositiveInput`]
    /// if `bandwidth` is not finite and strictly positive, or [`LogError::Overflow`] if the
    /// integrated power level is not finite.
    #[inline]
    pub fn try_integrated_power(self, bandwidth: Frequency) -> Result<Dbm, LogError> {
        if !self.0.is_finite() {
            return Err(LogError::NonFinite);
        }
        let bw_db = checked_log10_scaled(10.0, bandwidth.in_unit(hertz))?;
        let out = self.0 + bw_db;
        out.is_finite()
            .then_some(Dbm(out))
            .ok_or(LogError::Overflow)
    }
}

impl DbPerDecade {
    /// Convert a slope expressed in `dB/octave` to `dB/decade`.
    #[inline]
    pub fn from_db_per_octave(db_per_oct: f64) -> Self {
        Self(db_per_oct * OCTAVES_PER_DECADE)
    }

    /// Convert to `dB/octave`.
    #[inline]
    pub fn to_db_per_octave(self) -> f64 {
        self.0 / OCTAVES_PER_DECADE
    }
}

impl Mul<Decade> for DbPerDecade {
    type Output = Decibel;
    #[inline]
    fn mul(self, rhs: Decade) -> Decibel {
        Decibel(self.0 * rhs.0)
    }
}

impl Mul<DbPerDecade> for Decade {
    type Output = Decibel;
    #[inline]
    fn mul(self, rhs: DbPerDecade) -> Decibel {
        Decibel(self.0 * rhs.0)
    }
}

impl Mul<Octave> for DbPerDecade {
    type Output = Decibel;
    #[inline]
    fn mul(self, rhs: Octave) -> Decibel {
        Decibel(self.to_db_per_octave() * rhs.0)
    }
}

impl Mul<DbPerDecade> for Octave {
    type Output = Decibel;
    #[inline]
    fn mul(self, rhs: DbPerDecade) -> Decibel {
        Decibel(self.0 * rhs.to_db_per_octave())
    }
}

impl NoiseFigure {
    /// Construct from linear noise factor `F` (`NF = 10 log10(F)`).
    #[inline]
    pub fn from_noise_factor(factor: f64) -> Self {
        Self(10.0 * Elementary::log10(factor))
    }

    /// Checked construction from linear noise factor `F >= 1.0`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::InvalidNoiseFactor`] if `factor` is not finite or is less than `1.0`.
    #[inline]
    pub fn try_from_noise_factor(factor: f64) -> Result<Self, LogError> {
        if !factor.is_finite() || factor < 1.0 {
            return Err(LogError::InvalidNoiseFactor);
        }
        Ok(Self(10.0 * Elementary::log10(factor)))
    }

    /// Linear noise factor `F = 10^(NF / 10)`.
    #[inline]
    pub fn to_noise_factor(self) -> f64 {
        Elementary::powf(10.0_f64, self.0 / 10.0)
    }

    /// Equivalent input noise temperature `T_e = T_0 (F - 1)` at reference temperature `t0` (typically 290 K).
    #[inline]
    pub fn to_noise_temperature(self, t0: Temperature) -> TemperatureDifference {
        (t0.as_kelvin() * (self.to_noise_factor() - 1.0)) * delta_kelvin
    }

    /// Noise figure from equivalent input noise temperature `T_e` at reference `t0`.
    #[inline]
    pub fn from_noise_temperature(t_e: TemperatureDifference, t0: Temperature) -> Self {
        Self::from_noise_factor(1.0 + t_e.in_unit(delta_kelvin) / t0.as_kelvin())
    }

    /// Friis cascade formula `F_tot = F_1 + (F_2 - 1)/G_1 + (F_3 - 1)/(G_1 G_2) + ...`
    /// where each stage is `(noise_figure, available_power_gain_db)`.
    ///
    /// # Errors
    ///
    /// Returns [`LogError::InvalidNoiseFactor`] if any stage noise figure corresponds to a
    /// non-finite noise factor or one below `1.0`, [`LogError::NonFinite`] if any stage gain
    /// is not finite, or [`LogError::Overflow`] if cumulative gain or the cascaded noise
    /// factor overflows or underflows.
    pub fn friis_cascade(stages: &[(NoiseFigure, Decibel)]) -> Result<Self, LogError> {
        if stages.is_empty() {
            return Ok(Self::ZERO);
        }
        let mut f_total = stages[0].0.to_noise_factor();
        if !f_total.is_finite() || f_total < 1.0 {
            return Err(LogError::InvalidNoiseFactor);
        }
        let mut cum_gain = stages[0].1.try_to_power_ratio()?;
        for &(nf, gain) in &stages[1..] {
            let fi = nf.to_noise_factor();
            if !fi.is_finite() || fi < 1.0 {
                return Err(LogError::InvalidNoiseFactor);
            }
            f_total += (fi - 1.0) / cum_gain;
            if !f_total.is_finite() {
                return Err(LogError::Overflow);
            }
            cum_gain *= gain.try_to_power_ratio()?;
            if !cum_gain.is_finite() || cum_gain == 0.0 {
                return Err(LogError::Overflow);
            }
        }
        Self::try_from_noise_factor(f_total)
    }
}

impl Neper {
    /// Construct from linear amplitude ratio: `ln(|ratio|)`.
    #[inline]
    pub fn from_amplitude_ratio(ratio: f64) -> Self {
        Self(Elementary::ln(ratio.abs()))
    }

    /// Checked conversion from a positive finite linear amplitude ratio to [`Neper`].
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `ratio` is not finite and strictly positive.
    #[inline]
    pub fn try_from_amplitude_ratio(ratio: f64) -> Result<Self, LogError> {
        if !ratio.is_finite() || ratio <= 0.0 {
            return Err(LogError::NonPositiveInput);
        }
        Ok(Self(Elementary::ln(ratio)))
    }

    /// Construct from linear power ratio: `0.5 * ln(ratio)`.
    #[inline]
    pub fn from_power_ratio(ratio: f64) -> Self {
        Self(0.5 * Elementary::ln(ratio))
    }

    /// Convert back to a linear amplitude ratio: `e^Np`.
    #[inline]
    pub fn to_amplitude_ratio(self) -> f64 {
        Elementary::exp(self.0)
    }

    /// Convert back to a linear power ratio: `e^(2 Np)`.
    #[inline]
    pub fn to_power_ratio(self) -> f64 {
        Elementary::exp(2.0 * self.0)
    }

    /// Convert from [`Decibel`] (`1 Np = 20 / ln(10) dB`).
    #[inline]
    pub fn from_decibel(db: Decibel) -> Self {
        db.to_neper()
    }

    /// Convert to [`Decibel`] (`1 Np = 20 / ln(10) dB`).
    #[inline]
    pub fn to_decibel(self) -> Decibel {
        Decibel::from_neper(self)
    }
}

impl From<Decibel> for Neper {
    #[inline]
    fn from(value: Decibel) -> Self {
        value.to_neper()
    }
}

impl From<Neper> for Decibel {
    #[inline]
    fn from(value: Neper) -> Self {
        value.to_decibel()
    }
}

impl Octave {
    /// Number of octaves between frequencies `f1` and `f2`: `log2(f2 / f1)`.
    #[inline]
    pub fn from_frequencies(f1: Frequency, f2: Frequency) -> Self {
        Self(Elementary::log2(f2.in_unit(hertz) / f1.in_unit(hertz)))
    }

    /// Construct from a linear frequency ratio: `log2(ratio)`.
    #[inline]
    pub fn from_frequency_ratio(ratio: f64) -> Self {
        Self(Elementary::log2(ratio))
    }

    /// Checked conversion from a positive finite frequency ratio to [`Octave`].
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `ratio` is not finite and strictly positive.
    #[inline]
    pub fn try_from_frequency_ratio(ratio: f64) -> Result<Self, LogError> {
        if !ratio.is_finite() || ratio <= 0.0 {
            return Err(LogError::NonPositiveInput);
        }
        Ok(Self(Elementary::log2(ratio)))
    }

    /// Convert back to a linear frequency ratio: `2^oct`.
    #[inline]
    pub fn to_frequency_ratio(self) -> f64 {
        Elementary::exp2(self.0)
    }

    /// Convert to [`Decade`] (`1 dec = log2(10) oct`).
    #[inline]
    pub fn to_decades(self) -> Decade {
        Decade(self.0 / OCTAVES_PER_DECADE)
    }
}

impl Decade {
    /// Number of decades between frequencies `f1` and `f2`: `log10(f2 / f1)`.
    #[inline]
    pub fn from_frequencies(f1: Frequency, f2: Frequency) -> Self {
        Self(Elementary::log10(f2.in_unit(hertz) / f1.in_unit(hertz)))
    }

    /// Construct from a linear frequency ratio: `log10(ratio)`.
    #[inline]
    pub fn from_frequency_ratio(ratio: f64) -> Self {
        Self(Elementary::log10(ratio))
    }

    /// Checked conversion from a positive finite frequency ratio to [`Decade`].
    ///
    /// # Errors
    ///
    /// Returns [`LogError::NonPositiveInput`] if `ratio` is not finite and strictly positive,
    /// or [`LogError::Overflow`] if the result is not finite.
    #[inline]
    pub fn try_from_frequency_ratio(ratio: f64) -> Result<Self, LogError> {
        checked_log10_scaled(1.0, ratio).map(Self)
    }

    /// Convert back to a linear frequency ratio: `10^dec`.
    #[inline]
    pub fn to_frequency_ratio(self) -> f64 {
        Elementary::powf(10.0_f64, self.0)
    }

    /// Convert to [`Octave`] (`1 dec = log2(10) oct`).
    #[inline]
    pub fn to_octaves(self) -> Octave {
        Octave(self.0 * OCTAVES_PER_DECADE)
    }
}

impl From<Octave> for Decade {
    #[inline]
    fn from(value: Octave) -> Self {
        value.to_decades()
    }
}

impl From<Decade> for Octave {
    #[inline]
    fn from(value: Decade) -> Self {
        value.to_octaves()
    }
}
