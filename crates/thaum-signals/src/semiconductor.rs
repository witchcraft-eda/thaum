//! Strongly-typed semiconductor IC and analog/RF device engineering units.
//!
//! Provides zero-overhead `#[repr(transparent)]` value types for layout and
//! transistor-level sizing quantities that are commonly conflated with
//! base electrical quantities:
//!
//! - [`SheetResistance`] (`Ω/□`) — distinct from total [`Resistance`] (`Ω`)
//! - [`TransconductanceEfficiency`] (`gₘ/I_D` in `V⁻¹`) — distinct from [`Voltage`]
//! - [`GateCapPerWidth`] (`C_gg/W`, stored in `F/m`, displayed in `fF/µm`)
//! - [`GmPerWidth`] (`gₘ/W`, stored in `S/m`, displayed in `mS/mm`)
//! - [`GainBandwidth`] (`f_T·L`, stored in `Hz·m`, displayed in `GHz·µm`)

#[cfg(feature = "alloc")]
use alloc::format;
use core::fmt;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
#[cfg(feature = "alloc")]
use core::str::FromStr;
#[cfg(feature = "alloc")]
use thaum::ParseQuantityError;
use thaum::f64::{
    Capacitance, CapacitancePerLength, Current, ElectricalConductance, Frequency, InverseVoltage,
    Length, Resistance, Resistivity, Voltage, ampere, farad, farad_per_width, hertz, meter, ohm,
    ohm_meter, reciprocal_volt, siemens, volt,
};
#[cfg(feature = "serde")]
use thaum::format::try_roundtrip_value;
use thaum::format::{normalize_zero, roundtrip_value};
use thaum::{FloatClassification, Zero};

/// Invalid physical inputs or range failures in semiconductor IC calculations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SemiconductorError {
    /// An input or operand was `NaN` or infinite.
    #[error("semiconductor value must be finite")]
    NonFinite,
    /// A named physical input was zero or negative where a strictly positive value is required.
    #[error("expected strictly positive {0}")]
    NonPositive(&'static str),
    /// A named physical input was negative where a nonnegative value is required.
    #[error("expected nonnegative {0}")]
    Negative(&'static str),
    /// The calculation overflowed or underflowed the finite `f64` range.
    #[error("semiconductor calculation overflowed the finite range")]
    Overflow,
}

fn check_nonnegative(label: &'static str, value: f64) -> Result<f64, SemiconductorError> {
    if !value.is_finite() {
        return Err(SemiconductorError::NonFinite);
    }

    if value < 0.0 {
        return Err(SemiconductorError::Negative(label));
    }

    Ok(value)
}

fn check_positive(label: &'static str, value: f64) -> Result<f64, SemiconductorError> {
    if !value.is_finite() {
        return Err(SemiconductorError::NonFinite);
    }

    if value <= 0.0 {
        return Err(SemiconductorError::NonPositive(label));
    }

    Ok(value)
}

fn check_result(value: f64) -> Result<f64, SemiconductorError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(SemiconductorError::Overflow)
    }
}

/// Sheet resistance of a thin film or interconnect layer (`Ω/□`).
///
/// Distinct from [`Resistance`]: multiplying by the aspect ratio `L / W`
/// via [`SheetResistance::resistance`] yields a physical [`Resistance`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct SheetResistance(f64);

/// Transistor transconductance efficiency `gₘ / I_D`, stored in `V⁻¹` (`S/A`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct TransconductanceEfficiency(f64);

/// Gate capacitance per unit transistor width `C_gg / W`.
///
/// Stored in canonical SI units (`F/m`) and displayed in the IC engineering unit
/// `fF/um` (`1 fF/µm = 10⁻⁹ F/m`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct GateCapPerWidth(f64);

/// Transistor transconductance per unit width `gₘ / W`.
///
/// Stored in canonical SI units (`S/m`), numerically equal to `mS/mm` and `µS/µm`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct GmPerWidth(f64);

/// Device speed-length figure of merit `f_T · L` (gain-bandwidth length product).
///
/// Stored in canonical SI units (`Hz·m`) and displayed in the IC engineering unit
/// `GHz*um` (`1 GHz·µm = 10³ Hz·m`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct GainBandwidth(f64);

macro_rules! impl_semiconductor_traits {
    ($ty:ident, $zero_doc:literal) => {
        impl $ty {
            #[doc = $zero_doc]
            pub const ZERO: Self = Self(0.0);

            /// Return `true` if the underlying value is neither infinite nor `NaN`.
            #[must_use]
            #[inline]
            pub fn is_finite(self) -> bool {
                self.0.is_finite()
            }

            /// Return `true` if the underlying value is `NaN`.
            #[must_use]
            #[inline]
            pub fn is_nan(self) -> bool {
                self.0.is_nan()
            }

            /// Return `true` if the underlying value is positive or negative infinity.
            #[must_use]
            #[inline]
            pub fn is_infinite(self) -> bool {
                self.0.is_infinite()
            }

            /// Return the absolute value of `self`.
            #[must_use]
            #[inline]
            pub fn abs(self) -> Self {
                Self(self.0.abs())
            }

            /// Return the minimum of `self` and `other`, following [`f64::min`] semantics.
            #[must_use]
            #[inline]
            pub fn min(self, other: Self) -> Self {
                Self(self.0.min(other.0))
            }

            /// Return the maximum of `self` and `other`, following [`f64::max`] semantics.
            #[must_use]
            #[inline]
            pub fn max(self, other: Self) -> Self {
                Self(self.0.max(other.0))
            }

            /// Restrict `self` to `[min, max]`, following [`f64::clamp`] semantics.
            #[must_use]
            #[inline]
            pub fn clamp(self, min: Self, max: Self) -> Self {
                Self(self.0.clamp(min.0, max.0))
            }
        }

        impl Zero for $ty {
            const ZERO: Self = Self(0.0);

            #[inline]
            fn is_zero(&self) -> bool {
                self.0 == 0.0
            }
        }

        impl FloatClassification for $ty {
            #[inline]
            fn is_finite(&self) -> bool {
                self.0.is_finite()
            }

            #[inline]
            fn is_nan(&self) -> bool {
                self.0.is_nan()
            }

            #[inline]
            fn is_infinite(&self) -> bool {
                self.0.is_infinite()
            }
        }

        impl broomstick_core::Coordinate for $ty {
            type Repr = f64;

            #[inline]
            fn into_scalar(self) -> f64 {
                self.0
            }

            #[inline]
            fn from_scalar(value: f64) -> Self {
                Self(value)
            }
        }

        impl thaum::Coordinate for $ty {
            type Scalar = f64;
        }

        impl Add for $ty {
            type Output = Self;

            #[inline]
            fn add(self, rhs: Self) -> Self {
                Self(self.0 + rhs.0)
            }
        }

        impl Sub for $ty {
            type Output = Self;

            #[inline]
            fn sub(self, rhs: Self) -> Self {
                Self(self.0 - rhs.0)
            }
        }

        impl AddAssign for $ty {
            #[inline]
            fn add_assign(&mut self, rhs: Self) {
                self.0 += rhs.0;
            }
        }

        impl SubAssign for $ty {
            #[inline]
            fn sub_assign(&mut self, rhs: Self) {
                self.0 -= rhs.0;
            }
        }

        impl Neg for $ty {
            type Output = Self;

            #[inline]
            fn neg(self) -> Self {
                Self(-self.0)
            }
        }

        impl Mul<f64> for $ty {
            type Output = Self;

            #[inline]
            fn mul(self, rhs: f64) -> Self {
                Self(self.0 * rhs)
            }
        }

        impl Mul<$ty> for f64 {
            type Output = $ty;

            #[inline]
            fn mul(self, rhs: $ty) -> $ty {
                $ty(self * rhs.0)
            }
        }

        impl MulAssign<f64> for $ty {
            #[inline]
            fn mul_assign(&mut self, rhs: f64) {
                self.0 *= rhs;
            }
        }

        impl Div<f64> for $ty {
            type Output = Self;

            #[inline]
            fn div(self, rhs: f64) -> Self {
                Self(self.0 / rhs)
            }
        }

        impl DivAssign<f64> for $ty {
            #[inline]
            fn div_assign(&mut self, rhs: f64) {
                self.0 /= rhs;
            }
        }

        impl Div for $ty {
            type Output = f64;

            #[inline]
            fn div(self, rhs: Self) -> f64 {
                self.0 / rhs.0
            }
        }
    };
}

impl_semiconductor_traits!(SheetResistance, "Zero sheet resistance (`0 ohm/sq`).");
impl_semiconductor_traits!(
    TransconductanceEfficiency,
    "Zero transconductance efficiency (`0 V^-1`)."
);
impl_semiconductor_traits!(
    GateCapPerWidth,
    "Zero gate capacitance per width (`0 fF/um`)."
);
impl_semiconductor_traits!(GmPerWidth, "Zero transconductance per width (`0 mS/mm`).");
impl_semiconductor_traits!(
    GainBandwidth,
    "Zero gain-bandwidth length product (`0 GHz*um`)."
);

// ── SheetResistance ──────────────────────────────────────────────────────────

impl SheetResistance {
    /// Construct from a raw value in ohms per square (`Ω/□`).
    #[must_use]
    #[inline]
    pub const fn from_ohms_per_square(r_sq: f64) -> Self {
        Self(r_sq)
    }

    /// Checked construction from ohms per square (`Ω/□`), rejecting negative or non-finite values.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if `r_sq` is not finite, or
    /// [`SemiconductorError::Negative`] if `r_sq < 0`.
    #[inline]
    pub fn try_from_ohms_per_square(r_sq: f64) -> Result<Self, SemiconductorError> {
        check_nonnegative("sheet resistance", r_sq).map(Self)
    }

    /// Return the sheet resistance in ohms per square (`Ω/□`).
    #[must_use]
    #[inline]
    pub const fn ohms_per_square(self) -> f64 {
        self.0
    }

    /// Compute sheet resistance from bulk resistivity `rho` and film `thickness`: `R_□ = ρ / t`.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if either input is non-finite,
    /// [`SemiconductorError::Negative`] if `rho < 0`, [`SemiconductorError::NonPositive`] if
    /// `thickness <= 0`, or [`SemiconductorError::Overflow`] if the quotient overflows.
    #[inline]
    pub fn from_resistivity_and_thickness(
        rho: Resistivity,
        thickness: Length,
    ) -> Result<Self, SemiconductorError> {
        let rho_si = check_nonnegative("resistivity", rho.in_unit(ohm_meter))?;
        let t_si = check_positive("thickness", thickness.in_unit(meter))?;

        check_result(rho_si / t_si).map(Self)
    }

    /// Compute total trace or resistor [`Resistance`] for a rectangle of `length` and `width`:
    /// `R = R_□ · (L / W)`.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if any input is non-finite,
    /// [`SemiconductorError::Negative`] if `self < 0` or `length < 0`,
    /// [`SemiconductorError::NonPositive`] if `width <= 0`, or
    /// [`SemiconductorError::Overflow`] if the calculation overflows.
    #[inline]
    pub fn resistance(
        self,
        length: Length,
        width: Length,
    ) -> Result<Resistance, SemiconductorError> {
        let r_sq = check_nonnegative("sheet resistance", self.0)?;
        let l = check_nonnegative("length", length.in_unit(meter))?;
        let w = check_positive("width", width.in_unit(meter))?;

        let squares = check_result(l / w)?;
        let r = check_result(r_sq * squares)?;

        Ok(r * ohm)
    }
}

impl fmt::Display for SheetResistance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&normalize_zero(self.0), f)?;
        f.write_str(" ohm/sq")
    }
}

// ── TransconductanceEfficiency ───────────────────────────────────────────────

impl TransconductanceEfficiency {
    /// Construct from a raw `gₘ/I_D` value in `V⁻¹`.
    #[must_use]
    #[inline]
    pub const fn from_per_volt(val: f64) -> Self {
        Self(val)
    }

    /// Checked construction from `V⁻¹`, rejecting negative or non-finite values.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if `val` is not finite, or
    /// [`SemiconductorError::Negative`] if `val < 0`.
    #[inline]
    pub fn try_from_per_volt(val: f64) -> Result<Self, SemiconductorError> {
        check_nonnegative("transconductance efficiency", val).map(Self)
    }

    /// Return the transconductance efficiency `gₘ/I_D` in `V⁻¹`.
    #[must_use]
    #[inline]
    pub const fn per_volt(self) -> f64 {
        self.0
    }

    /// Compute `gₘ/I_D` from small-signal transconductance `gm` and bias drain current `id`.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if either input is non-finite,
    /// [`SemiconductorError::Negative`] if `gm < 0`, [`SemiconductorError::NonPositive`] if
    /// `id <= 0`, or [`SemiconductorError::Overflow`] if the quotient overflows.
    #[inline]
    pub fn from_gm_and_id(
        gm: ElectricalConductance,
        id: Current,
    ) -> Result<Self, SemiconductorError> {
        let gm_si = check_nonnegative("transconductance", gm.in_unit(siemens))?;
        let id_si = check_positive("drain current", id.in_unit(ampere))?;

        check_result(gm_si / id_si).map(Self)
    }

    /// Small-signal transconductance at drain current `id`: `gₘ = (gₘ/I_D) · I_D`.
    #[must_use]
    #[inline]
    pub fn transconductance(self, id: Current) -> ElectricalConductance {
        (self.0 * id.in_unit(ampere)) * siemens
    }

    /// Required bias drain current to achieve transconductance `gm`: `I_D = gₘ / (gₘ/I_D)`.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if either input is non-finite,
    /// [`SemiconductorError::NonPositive`] if `self <= 0`, [`SemiconductorError::Negative`] if
    /// `gm < 0`, or [`SemiconductorError::Overflow`] if the quotient overflows.
    #[inline]
    pub fn drain_current(self, gm: ElectricalConductance) -> Result<Current, SemiconductorError> {
        let eff = check_positive("transconductance efficiency", self.0)?;
        let gm_si = check_nonnegative("transconductance", gm.in_unit(siemens))?;

        let id = check_result(gm_si / eff)?;

        Ok(id * ampere)
    }

    /// Effective inversion overdrive voltage `V* = 2 / (gₘ/I_D)`.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if `self` is non-finite,
    /// [`SemiconductorError::NonPositive`] if `self <= 0`, or
    /// [`SemiconductorError::Overflow`] if the reciprocal overflows.
    #[inline]
    pub fn overdrive_voltage_approx(self) -> Result<Voltage, SemiconductorError> {
        let eff = check_positive("transconductance efficiency", self.0)?;

        let v_star = check_result(2.0 / eff)?;

        Ok(v_star * volt)
    }

    /// Convert to [`InverseVoltage`] (`V⁻¹`).
    #[must_use]
    #[inline]
    pub fn to_inverse_voltage(self) -> InverseVoltage {
        self.0 * reciprocal_volt
    }

    /// Convert from [`InverseVoltage`] (`V⁻¹`).
    #[must_use]
    #[inline]
    pub fn from_inverse_voltage(v: InverseVoltage) -> Self {
        Self(v.in_unit(reciprocal_volt))
    }
}

impl fmt::Display for TransconductanceEfficiency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&normalize_zero(self.0), f)?;
        f.write_str(" V^-1")
    }
}

// ── GateCapPerWidth ──────────────────────────────────────────────────────────

impl GateCapPerWidth {
    /// Construct from canonical SI farads per meter (`F/m`).
    #[must_use]
    #[inline]
    pub const fn from_f_per_m(val: f64) -> Self {
        Self(val)
    }

    /// Checked construction from `F/m`, rejecting negative or non-finite values.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if `val` is not finite, or
    /// [`SemiconductorError::Negative`] if `val < 0`.
    #[inline]
    pub fn try_from_f_per_m(val: f64) -> Result<Self, SemiconductorError> {
        check_nonnegative("gate capacitance per width", val).map(Self)
    }

    /// Return the capacitance per unit width in canonical SI (`F/m`).
    #[must_use]
    #[inline]
    pub const fn f_per_m(self) -> f64 {
        self.0
    }

    /// Construct from femtofarads per micrometer (`fF/µm`, where `1 fF/µm = 10⁻⁹ F/m`).
    #[must_use]
    #[inline]
    pub const fn from_ff_per_um(val: f64) -> Self {
        Self(val / 1e9)
    }

    /// Checked construction from `fF/µm`, rejecting negative, non-finite, or underflowing values.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if `val` is not finite,
    /// [`SemiconductorError::Negative`] if `val < 0`, or
    /// [`SemiconductorError::Overflow`] if converting to `F/m` underflows a nonzero input to zero.
    #[inline]
    pub fn try_from_ff_per_um(val: f64) -> Result<Self, SemiconductorError> {
        let ff = check_nonnegative("gate capacitance per width", val)?;
        let si = ff / 1e9;
        if !si.is_finite() || (ff != 0.0 && si == 0.0) {
            return Err(SemiconductorError::Overflow);
        }

        Ok(Self(si))
    }

    /// Return the capacitance per unit width in `fF/µm`.
    #[must_use]
    #[inline]
    pub const fn ff_per_um(self) -> f64 {
        self.0 * 1e9
    }

    /// Compute gate capacitance per width from total gate capacitance `cap` and `width`.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if either input is non-finite,
    /// [`SemiconductorError::Negative`] if `cap < 0`, [`SemiconductorError::NonPositive`] if
    /// `width <= 0`, or [`SemiconductorError::Overflow`] if the quotient overflows.
    #[inline]
    pub fn from_capacitance_and_width(
        cap: Capacitance,
        width: Length,
    ) -> Result<Self, SemiconductorError> {
        let c_si = check_nonnegative("capacitance", cap.in_unit(farad))?;
        let w_si = check_positive("width", width.in_unit(meter))?;

        check_result(c_si / w_si).map(Self)
    }

    /// Total gate capacitance for a transistor of channel `width`: `C = (C/W) · W`.
    #[must_use]
    #[inline]
    pub fn capacitance(self, width: Length) -> Capacitance {
        (self.0 * width.in_unit(meter)) * farad
    }

    /// Convert to [`CapacitancePerLength`] (`F/m`).
    #[must_use]
    #[inline]
    pub fn to_capacitance_per_length(self) -> CapacitancePerLength {
        self.0 * farad_per_width
    }

    /// Convert from [`CapacitancePerLength`] (`F/m`).
    #[must_use]
    #[inline]
    pub fn from_capacitance_per_length(c: CapacitancePerLength) -> Self {
        Self(c.in_unit(farad_per_width))
    }
}

impl fmt::Display for GateCapPerWidth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let value = roundtrip_value(self.0, self.ff_per_um(), |v| v / 1e9);
        fmt::Display::fmt(&value, f)?;
        f.write_str(" fF/um")
    }
}

// ── GmPerWidth ───────────────────────────────────────────────────────────────

impl GmPerWidth {
    /// Construct from canonical SI siemens per meter (`S/m`, numerically equal to `mS/mm`).
    #[must_use]
    #[inline]
    pub const fn from_s_per_m(val: f64) -> Self {
        Self(val)
    }

    /// Checked construction from `S/m`, rejecting negative or non-finite values.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if `val` is not finite, or
    /// [`SemiconductorError::Negative`] if `val < 0`.
    #[inline]
    pub fn try_from_s_per_m(val: f64) -> Result<Self, SemiconductorError> {
        check_nonnegative("transconductance per width", val).map(Self)
    }

    /// Return the transconductance per unit width in canonical SI (`S/m`).
    #[must_use]
    #[inline]
    pub const fn s_per_m(self) -> f64 {
        self.0
    }

    /// Construct from millisiemens per millimeter (`mS/mm`, where `1 mS/mm = 1 S/m`).
    #[must_use]
    #[inline]
    pub const fn from_ms_per_mm(val: f64) -> Self {
        Self(val)
    }

    /// Checked construction from `mS/mm`, rejecting negative or non-finite values.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if `val` is not finite, or
    /// [`SemiconductorError::Negative`] if `val < 0`.
    #[inline]
    pub fn try_from_ms_per_mm(val: f64) -> Result<Self, SemiconductorError> {
        Self::try_from_s_per_m(val)
    }

    /// Return the transconductance per unit width in `mS/mm`.
    #[must_use]
    #[inline]
    pub const fn ms_per_mm(self) -> f64 {
        self.0
    }

    /// Construct from microsiemens per micrometer (`µS/µm`, where `1 µS/µm = 1 S/m = 1 mS/mm`).
    #[must_use]
    #[inline]
    pub const fn from_us_per_um(val: f64) -> Self {
        Self(val)
    }

    /// Checked construction from `µS/µm`, rejecting negative or non-finite values.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if `val` is not finite, or
    /// [`SemiconductorError::Negative`] if `val < 0`.
    #[inline]
    pub fn try_from_us_per_um(val: f64) -> Result<Self, SemiconductorError> {
        Self::try_from_s_per_m(val)
    }

    /// Return the transconductance per unit width in `µS/µm`.
    #[must_use]
    #[inline]
    pub const fn us_per_um(self) -> f64 {
        self.0
    }

    /// Compute normalized transconductance `gₘ/W` from `gm` and channel `width`.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if either input is non-finite,
    /// [`SemiconductorError::Negative`] if `gm < 0`, [`SemiconductorError::NonPositive`] if
    /// `width <= 0`, or [`SemiconductorError::Overflow`] if the quotient overflows.
    #[inline]
    pub fn from_gm_and_width(
        gm: ElectricalConductance,
        width: Length,
    ) -> Result<Self, SemiconductorError> {
        let gm_si = check_nonnegative("transconductance", gm.in_unit(siemens))?;
        let w_si = check_positive("width", width.in_unit(meter))?;

        check_result(gm_si / w_si).map(Self)
    }

    /// Total small-signal transconductance for a transistor of channel `width`: `gₘ = (gₘ/W) · W`.
    #[must_use]
    #[inline]
    pub fn transconductance(self, width: Length) -> ElectricalConductance {
        (self.0 * width.in_unit(meter)) * siemens
    }

    /// Intrinsic unity-current-gain transit frequency `f_T = (gₘ/W) / (2π · C_gg/W)`.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if either input is non-finite,
    /// [`SemiconductorError::Negative`] if `self < 0`, [`SemiconductorError::NonPositive`] if
    /// `gate_cap <= 0`, or [`SemiconductorError::Overflow`] if the quotient overflows.
    #[inline]
    pub fn transit_frequency(
        self,
        gate_cap: GateCapPerWidth,
    ) -> Result<Frequency, SemiconductorError> {
        let gm_w = check_nonnegative("transconductance per width", self.0)?;
        let cgg_w = check_positive("gate capacitance per width", gate_cap.0)?;

        let denom = core::f64::consts::TAU * cgg_w;
        let f_t = if denom.is_finite() {
            gm_w / denom
        } else {
            (gm_w / cgg_w) / core::f64::consts::TAU
        };

        check_result(f_t).map(|hz| hz * hertz)
    }
}

impl fmt::Display for GmPerWidth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&normalize_zero(self.0), f)?;
        f.write_str(" mS/mm")
    }
}

// ── GainBandwidth ────────────────────────────────────────────────────────────

impl GainBandwidth {
    /// Construct from canonical SI hertz-meters (`Hz·m`).
    #[must_use]
    #[inline]
    pub const fn from_hz_m(val: f64) -> Self {
        Self(val)
    }

    /// Checked construction from `Hz·m`, rejecting negative or non-finite values.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if `val` is not finite, or
    /// [`SemiconductorError::Negative`] if `val < 0`.
    #[inline]
    pub fn try_from_hz_m(val: f64) -> Result<Self, SemiconductorError> {
        check_nonnegative("gain-bandwidth product", val).map(Self)
    }

    /// Return the speed-length figure of merit in canonical SI (`Hz·m`).
    #[must_use]
    #[inline]
    pub const fn hz_m(self) -> f64 {
        self.0
    }

    /// Construct from gigahertz-micrometers (`GHz·µm`, where `1 GHz·µm = 10³ Hz·m`).
    #[must_use]
    #[inline]
    pub const fn from_ghz_um(val: f64) -> Self {
        Self(val * 1e3)
    }

    /// Checked construction from `GHz·µm`, rejecting negative, non-finite, or overflowing values.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if `val` is not finite,
    /// [`SemiconductorError::Negative`] if `val < 0`, or
    /// [`SemiconductorError::Overflow`] if scaling to `Hz·m` overflows.
    #[inline]
    pub fn try_from_ghz_um(val: f64) -> Result<Self, SemiconductorError> {
        let ghz_um = check_nonnegative("gain-bandwidth product", val)?;

        check_result(ghz_um * 1e3).map(Self)
    }

    /// Return the speed-length figure of merit in `GHz·µm`.
    #[must_use]
    #[inline]
    pub const fn ghz_um(self) -> f64 {
        self.0 / 1e3
    }

    /// Compute speed-length figure of merit from transit/cutoff frequency `f` and channel `length`.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if either input is non-finite,
    /// [`SemiconductorError::Negative`] if `f < 0` or `length < 0`, or
    /// [`SemiconductorError::Overflow`] if the product overflows.
    #[inline]
    pub fn from_frequency_and_length(
        f: Frequency,
        length: Length,
    ) -> Result<Self, SemiconductorError> {
        let f_si = check_nonnegative("frequency", f.in_unit(hertz))?;
        let l_si = check_nonnegative("length", length.in_unit(meter))?;

        check_result(f_si * l_si).map(Self)
    }

    /// Evaluate the frequency at channel `length`: `f = (f_T · L) / L`.
    ///
    /// # Errors
    ///
    /// Returns [`SemiconductorError::NonFinite`] if either input is non-finite,
    /// [`SemiconductorError::Negative`] if `self < 0`, [`SemiconductorError::NonPositive`] if
    /// `length <= 0`, or [`SemiconductorError::Overflow`] if the quotient overflows.
    #[inline]
    pub fn frequency_at_length(self, length: Length) -> Result<Frequency, SemiconductorError> {
        let fom = check_nonnegative("gain-bandwidth product", self.0)?;
        let l_si = check_positive("length", length.in_unit(meter))?;

        check_result(fom / l_si).map(|hz| hz * hertz)
    }
}

impl fmt::Display for GainBandwidth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let value = roundtrip_value(self.0, self.ghz_um(), |v| v * 1e3);
        fmt::Display::fmt(&value, f)?;
        f.write_str(" GHz*um")
    }
}

// ── Parsing (`alloc`) ────────────────────────────────────────────────────────

#[cfg(feature = "alloc")]
fn eq_no_ws(text: &str, expected: &str) -> bool {
    text.chars()
        .filter(|c| !c.is_whitespace())
        .eq(expected.chars())
}

#[cfg(feature = "alloc")]
fn strip_ascii_suffix_ignore_case<'a>(text: &'a str, suffix: &str) -> Option<&'a str> {
    let split = text.len().checked_sub(suffix.len())?;
    let (head, tail) = text.split_at_checked(split)?;
    tail.eq_ignore_ascii_case(suffix).then_some(head)
}

#[cfg(feature = "alloc")]
fn parse_prefixed_symbol(token: &str, base: &str) -> Option<i8> {
    let prefix = token.strip_suffix(base)?;
    if prefix.is_empty() {
        Some(0)
    } else {
        thaum::SiPrefix::from_symbol(prefix).map(thaum::SiPrefix::exponent)
    }
}

#[cfg(feature = "alloc")]
fn checked_nonnegative_scaled(
    text: &str,
    label: &str,
    parse_unit: impl FnOnce(&str) -> Option<i8>,
) -> Result<f64, ParseQuantityError> {
    let (v, unit) = thaum::parsing::split_quantity(text)?;
    if v < 0.0 {
        return Err(ParseQuantityError::new(format!(
            "{label} cannot be negative"
        )));
    }

    let exp = parse_unit(unit).ok_or_else(|| {
        ParseQuantityError::new(format!("expected {label}, found units '{unit}'"))
    })?;

    let si = thaum::conversion::scale_from_prefix_exact(v, exp);
    if !si.is_finite() || (v != 0.0 && si == 0.0) {
        return Err(ParseQuantityError::new(
            "quantity is outside the representable range",
        ));
    }

    Ok(si)
}

#[cfg(feature = "alloc")]
fn parse_sheet_resistance_unit(unit: &str) -> Option<i8> {
    let (lhs, rhs) = unit.split_once('/')?;
    if rhs.contains('/') {
        return None;
    }

    let rhs = rhs.trim();
    let valid_denom = rhs == "□"
        || rhs.eq_ignore_ascii_case("sq")
        || rhs.eq_ignore_ascii_case("square")
        || rhs.eq_ignore_ascii_case("squares");
    if !valid_denom {
        return None;
    }

    let lhs = lhs.trim();
    let prefix = lhs
        .strip_suffix('Ω')
        .or_else(|| lhs.strip_suffix('Ω'))
        .or_else(|| strip_ascii_suffix_ignore_case(lhs, "ohms"))
        .or_else(|| strip_ascii_suffix_ignore_case(lhs, "ohm"))?;

    if prefix.is_empty() {
        Some(0)
    } else {
        thaum::SiPrefix::from_symbol(prefix).map(thaum::SiPrefix::exponent)
    }
}

#[cfg(feature = "alloc")]
fn parse_gm_over_id_unit(unit: &str) -> Option<i8> {
    if eq_no_ws(unit, "V^-1") || eq_no_ws(unit, "V⁻¹") {
        return Some(0);
    }

    let (lhs, rhs) = unit.split_once('/')?;
    if rhs.contains('/') {
        return None;
    }

    let lhs = lhs.trim();
    let rhs = rhs.trim();

    if lhs == "1" {
        let e_v = parse_prefixed_symbol(rhs, "V")?;
        return Some(-e_v);
    }

    let e_s = parse_prefixed_symbol(lhs, "S")?;
    let e_a = parse_prefixed_symbol(rhs, "A")?;
    Some(e_s - e_a)
}

#[cfg(feature = "alloc")]
fn parse_gate_cap_per_width_unit(unit: &str) -> Option<i8> {
    let (lhs, rhs) = unit.split_once('/')?;
    if rhs.contains('/') {
        return None;
    }

    let e_f = parse_prefixed_symbol(lhs.trim(), "F")?;
    let e_m = parse_prefixed_symbol(rhs.trim(), "m")?;
    Some(e_f - e_m)
}

#[cfg(feature = "alloc")]
fn parse_gm_per_width_unit(unit: &str) -> Option<i8> {
    let (lhs, rhs) = unit.split_once('/')?;
    if rhs.contains('/') {
        return None;
    }

    let e_s = parse_prefixed_symbol(lhs.trim(), "S")?;
    let e_m = parse_prefixed_symbol(rhs.trim(), "m")?;
    Some(e_s - e_m)
}

#[cfg(feature = "alloc")]
fn parse_gain_bandwidth_unit(unit: &str) -> Option<i8> {
    let (lhs, rhs) = if let Some((l, r)) = unit.split_once(['*', '·', '⋅']) {
        if r.contains(['*', '·', '⋅']) {
            return None;
        }
        (l.trim(), r.trim())
    } else {
        let mut parts = unit.split_whitespace();
        let l = parts.next()?;
        let r = parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        (l, r)
    };

    if lhs.contains(char::is_whitespace) || rhs.contains(char::is_whitespace) {
        return None;
    }

    if let (Some(e_hz), Some(e_m)) = (
        parse_prefixed_symbol(lhs, "Hz"),
        parse_prefixed_symbol(rhs, "m"),
    ) {
        return Some(e_hz + e_m);
    }

    if let (Some(e_m), Some(e_hz)) = (
        parse_prefixed_symbol(lhs, "m"),
        parse_prefixed_symbol(rhs, "Hz"),
    ) {
        return Some(e_hz + e_m);
    }

    None
}

#[cfg(feature = "alloc")]
impl FromStr for SheetResistance {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        checked_nonnegative_scaled(
            text,
            "sheet resistance (ohm/sq)",
            parse_sheet_resistance_unit,
        )
        .map(Self)
    }
}

#[cfg(feature = "alloc")]
impl FromStr for TransconductanceEfficiency {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        checked_nonnegative_scaled(
            text,
            "transconductance efficiency (V^-1)",
            parse_gm_over_id_unit,
        )
        .map(Self)
    }
}

#[cfg(feature = "alloc")]
impl FromStr for GateCapPerWidth {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        checked_nonnegative_scaled(
            text,
            "gate capacitance per width (fF/um)",
            parse_gate_cap_per_width_unit,
        )
        .map(Self)
    }
}

#[cfg(feature = "alloc")]
impl FromStr for GmPerWidth {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        checked_nonnegative_scaled(
            text,
            "transconductance per width (mS/mm)",
            parse_gm_per_width_unit,
        )
        .map(Self)
    }
}

#[cfg(feature = "alloc")]
impl FromStr for GainBandwidth {
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        checked_nonnegative_scaled(
            text,
            "gain-bandwidth product (GHz*um)",
            parse_gain_bandwidth_unit,
        )
        .map(Self)
    }
}

// ── Serde (`serde`) ──────────────────────────────────────────────────────────

#[cfg(feature = "serde")]
macro_rules! impl_direct_serde {
    ($ty:ident, $err_label:literal, $de_label:literal) => {
        impl serde::Serialize for $ty {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                if !self.0.is_finite() {
                    return Err(serde::ser::Error::custom(concat!(
                        "cannot serialize a non-finite ",
                        $err_label,
                        " value"
                    )));
                }

                serializer.collect_str(self)
            }
        }

        impl<'de> serde::Deserialize<'de> for $ty {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                thaum::serde_prefixed::deserialize_quantity(deserializer, $de_label)
            }
        }
    };
}

#[cfg(feature = "serde")]
impl_direct_serde!(
    SheetResistance,
    "sheet resistance",
    "sheet resistance (ohm/sq)"
);
#[cfg(feature = "serde")]
impl_direct_serde!(
    TransconductanceEfficiency,
    "transconductance efficiency",
    "transconductance efficiency (V^-1)"
);
#[cfg(feature = "serde")]
impl_direct_serde!(
    GmPerWidth,
    "transconductance per width",
    "transconductance per width (mS/mm)"
);

#[cfg(feature = "serde")]
impl serde::Serialize for GateCapPerWidth {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if !self.0.is_finite() {
            return Err(serde::ser::Error::custom(
                "cannot serialize a non-finite gate capacitance per width value",
            ));
        }

        if let Some(ff_um) = try_roundtrip_value(self.0, self.ff_per_um(), |v| v / 1e9) {
            serializer.collect_str(&format_args!("{ff_um} fF/um"))
        } else {
            let si = normalize_zero(self.0);
            serializer.collect_str(&format_args!("{si} F/m"))
        }
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for GateCapPerWidth {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        thaum::serde_prefixed::deserialize_quantity(
            deserializer,
            "gate capacitance per width (fF/um)",
        )
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for GainBandwidth {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if !self.0.is_finite() {
            return Err(serde::ser::Error::custom(
                "cannot serialize a non-finite gain-bandwidth product value",
            ));
        }

        if let Some(ghz_um) = try_roundtrip_value(self.0, self.ghz_um(), |v| v * 1e3) {
            serializer.collect_str(&format_args!("{ghz_um} GHz*um"))
        } else {
            let si = normalize_zero(self.0);
            serializer.collect_str(&format_args!("{si} Hz*m"))
        }
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for GainBandwidth {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        thaum::serde_prefixed::deserialize_quantity(deserializer, "gain-bandwidth product (GHz*um)")
    }
}
