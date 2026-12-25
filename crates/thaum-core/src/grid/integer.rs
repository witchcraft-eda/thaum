use super::{GridError, Rounding};

/// Exact grid over signed counts, such as picometers or nanoseconds.
/// Both coordinates and ticks can use the full `i64` range. Intermediates
/// use `i128`, including when the origin and coordinate have opposite signs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegerGrid {
    origin: i64,
    step: i64,
}

impl IntegerGrid {
    /// Construct a zero-origin integer grid with positive spacing `step`.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::InvalidStep`] if `step <= 0`.
    pub fn new(step: i64) -> Result<Self, GridError> {
        Self::with_origin(0, step)
    }

    /// Construct an integer grid starting at `origin` with positive spacing `step`.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::InvalidStep`] if `step <= 0`.
    pub fn with_origin(origin: i64, step: i64) -> Result<Self, GridError> {
        if step <= 0 {
            return Err(GridError::InvalidStep);
        }
        Ok(Self { origin, step })
    }

    /// Coordinate corresponding to tick zero.
    pub fn origin(self) -> i64 {
        self.origin
    }

    /// Positive spacing between adjacent ticks.
    pub fn step(self) -> i64 {
        self.step
    }

    /// Compute the coordinate for `tick` (`origin + tick * step`).
    ///
    /// # Errors
    ///
    /// Returns [`GridError::IntegerOverflow`] if the resulting coordinate overflows `i64`.
    pub fn from_ticks(self, tick: i64) -> Result<i64, GridError> {
        let value = i128::from(tick) * i128::from(self.step) + i128::from(self.origin);
        i64::try_from(value).map_err(|_| GridError::IntegerOverflow)
    }

    /// Map `value` to the nearest tick index using [`Rounding::Nearest`].
    ///
    /// # Errors
    ///
    /// Returns [`GridError::IntegerOverflow`] if the resulting tick index overflows `i64`.
    pub fn to_ticks(self, value: i64) -> Result<i64, GridError> {
        self.to_ticks_with(value, Rounding::Nearest)
    }

    /// Map `value` to a signed tick index using the specified `rounding` mode.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::IntegerOverflow`] if the resulting tick index overflows `i64`.
    pub fn to_ticks_with(self, value: i64, rounding: Rounding) -> Result<i64, GridError> {
        let offset = i128::from(value) - i128::from(self.origin);
        let width = i128::from(self.step);
        let quotient = offset / width;
        let remainder = offset % width;

        let advance = match rounding {
            Rounding::Floor => remainder < 0,
            Rounding::Ceil => remainder > 0,
            Rounding::TowardZero => false,
            Rounding::Nearest => remainder.abs() * 2 >= width,
            Rounding::NearestEven => {
                let twice = remainder.abs() * 2;
                twice > width || (twice == width && quotient % 2 != 0)
            }
        };
        let tick = if advance {
            quotient + remainder.signum()
        } else {
            quotient
        };
        i64::try_from(tick).map_err(|_| GridError::IntegerOverflow)
    }

    /// Snap `value` to the nearest grid point using [`Rounding::Nearest`].
    ///
    /// # Errors
    ///
    /// Returns [`GridError::IntegerOverflow`] if the intermediate tick or snapped coordinate overflows `i64`.
    pub fn round(self, value: i64) -> Result<i64, GridError> {
        self.round_with(value, Rounding::Nearest)
    }

    /// Snap `value` to a grid point using the specified `rounding` mode.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::IntegerOverflow`] if the intermediate tick or snapped coordinate overflows `i64`.
    pub fn round_with(self, value: i64, rounding: Rounding) -> Result<i64, GridError> {
        self.from_ticks(self.to_ticks_with(value, rounding)?)
    }

    /// Snap a typed integer quantity (`Quantity<K, i64>`) to the nearest grid point.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::IntegerOverflow`] if the intermediate tick or snapped coordinate overflows `i64`.
    pub fn round_quantity<K: crate::LinearKind>(
        self,
        value: crate::Quantity<K, i64>,
    ) -> Result<crate::Quantity<K, i64>, GridError> {
        self.round_quantity_with(value, Rounding::Nearest)
    }

    /// Snap a typed integer quantity (`Quantity<K, i64>`) with an explicit rounding mode.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::IntegerOverflow`] if the intermediate tick or snapped coordinate overflows `i64`.
    pub fn round_quantity_with<K: crate::LinearKind>(
        self,
        value: crate::Quantity<K, i64>,
        rounding: Rounding,
    ) -> Result<crate::Quantity<K, i64>, GridError> {
        self.round_with(value.raw(), rounding)
            .map(crate::Quantity::from_raw)
    }
}

/// Converts between floating-point physical quantities (`Quantity<K, f64>`) and exact integer
/// database-unit coordinates (`Quantity<K, i64>`), such as nanometer or picometer layout DBUs.
pub struct DbuScale<K = crate::kinds::Length> {
    unit_per_dbu: crate::Quantity<K, f64>,
}

impl<K> Copy for DbuScale<K> {}

impl<K> Clone for DbuScale<K> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<K> PartialEq for DbuScale<K> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.unit_per_dbu == other.unit_per_dbu
    }
}

impl<K: crate::LinearKind> core::fmt::Debug for DbuScale<K> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DbuScale")
            .field("unit_per_dbu", &self.unit_per_dbu)
            .finish()
    }
}

impl<K: crate::LinearKind> DbuScale<K> {
    /// Construct a DBU scale from the physical size of one integer database unit.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::InvalidStep`] if `unit_per_dbu` is not positive and finite.
    pub fn new(unit_per_dbu: crate::Quantity<K, f64>) -> Result<Self, GridError> {
        if !unit_per_dbu.is_finite() || !unit_per_dbu.is_positive() {
            return Err(GridError::InvalidStep);
        }
        Ok(Self { unit_per_dbu })
    }

    /// Physical quantity represented by one integer database unit.
    #[inline]
    pub const fn unit_per_dbu(self) -> crate::Quantity<K, f64> {
        self.unit_per_dbu
    }

    /// Convert an exact integer DBU coordinate into a floating-point quantity.
    #[inline]
    pub fn to_quantity(self, dbu: crate::Quantity<K, i64>) -> crate::Quantity<K, f64> {
        self.unit_per_dbu * (dbu.raw() as f64)
    }

    /// Quantize a floating-point quantity into exact integer DBUs using the requested rounding mode.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::InvalidCoordinate`] if `value` is non-finite, or
    /// [`GridError::IntegerOverflow`] if the quantized DBU count falls outside the `i64` range.
    pub fn try_from_quantity(
        self,
        value: crate::Quantity<K, f64>,
        rounding: Rounding,
    ) -> Result<crate::Quantity<K, i64>, GridError> {
        use broomstick_core::Float;
        if !value.is_finite() {
            return Err(GridError::InvalidCoordinate);
        }
        let ratio = value.0 / self.unit_per_dbu.0;
        if !ratio.is_finite() {
            return Err(GridError::IntegerOverflow);
        }
        let rounded = match rounding {
            Rounding::Floor => Float::floor(ratio),
            Rounding::Ceil => Float::ceil(ratio),
            Rounding::TowardZero => Float::trunc(ratio),
            Rounding::Nearest => Float::round(ratio),
            Rounding::NearestEven => Float::round_ties_even(ratio),
        };
        // Reject values outside the exact f64 -> i64 range ([-2^63, 2^63)).
        if !rounded.is_finite()
            || rounded < -9_223_372_036_854_775_808.0
            || rounded >= 9_223_372_036_854_775_808.0
        {
            return Err(GridError::IntegerOverflow);
        }
        Ok(crate::Quantity::from_raw(rounded as i64))
    }

    /// Quantize a floating-point quantity to the nearest integer DBU.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::InvalidCoordinate`] if `value` is non-finite, or
    /// [`GridError::IntegerOverflow`] if the quantized DBU count falls outside the `i64` range.
    #[inline]
    pub fn from_quantity(
        self,
        value: crate::Quantity<K, f64>,
    ) -> Result<crate::Quantity<K, i64>, GridError> {
        self.try_from_quantity(value, Rounding::Nearest)
    }

    /// Quantize a floating-point quantity and snap the resulting integer coordinate to `grid`.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::InvalidCoordinate`] if `value` is non-finite, or
    /// [`GridError::IntegerOverflow`] if quantization or snapping to `grid` overflows `i64`.
    pub fn snap(
        self,
        value: crate::Quantity<K, f64>,
        grid: IntegerGrid,
        rounding: Rounding,
    ) -> Result<crate::Quantity<K, i64>, GridError> {
        let raw = self.try_from_quantity(value, rounding)?;
        grid.round_quantity_with(raw, rounding)
    }
}
