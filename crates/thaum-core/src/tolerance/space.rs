use super::{ToleranceError, scaled_error, validate};
use crate::{QuantitySpace, RealScalar, Zero};

/// Per-coordinate absolute tolerances for a named linear space, plus a common
/// relative tolerance. Each field's tolerance is expressed in its own quantity.
/// scaled_error uses the maximum normalized component error, so no field can
/// hide a tolerance violation in a larger state. Zero-dimensional spaces pass.
pub struct SpaceTolerance<S: QuantitySpace> {
    absolute: S::Array<S::Scalar>,
    relative: S::Scalar,
}

impl<S: QuantitySpace> Clone for SpaceTolerance<S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: QuantitySpace> Copy for SpaceTolerance<S> {}

impl<S: QuantitySpace> PartialEq for SpaceTolerance<S>
where
    S::Scalar: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.absolute.as_ref() == other.absolute.as_ref() && self.relative == other.relative
    }
}

impl<S: QuantitySpace> core::fmt::Debug for SpaceTolerance<S>
where
    S::Scalar: RealScalar,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut absolute = S::splat(0.0_f64);
        for (target, value) in absolute.as_mut().iter_mut().zip(self.absolute.as_ref()) {
            *target = value.to_f64();
        }
        f.debug_struct("SpaceTolerance")
            .field("absolute_si", &absolute.as_ref())
            .field("relative", &self.relative.to_f64())
            .finish()
    }
}

impl<S: QuantitySpace> SpaceTolerance<S>
where
    S::Scalar: RealScalar,
{
    /// Construct a space tolerance from per-coordinate absolute limits and a shared relative limit.
    ///
    /// # Errors
    /// Returns [`ToleranceError`] if `relative` or any coordinate of `absolute` is negative or non-finite.
    pub fn new(absolute: S, relative: S::Scalar) -> Result<Self, ToleranceError> {
        validate(0.0, relative.to_f64())?;
        let absolute = absolute.into_coordinates();

        for value in absolute.as_ref() {
            validate(value.to_f64(), relative.to_f64())?;
        }

        Ok(Self { absolute, relative })
    }

    /// Use only per-coordinate absolute tolerances; the relative component is zero.
    ///
    /// # Errors
    /// Returns [`ToleranceError`] if any coordinate of `absolute` is negative or non-finite.
    pub fn from_absolute(absolute: S) -> Result<Self, ToleranceError> {
        Self::new(absolute, S::Scalar::zero())
    }

    /// Use only a shared relative tolerance; every absolute component is zero.
    ///
    /// # Errors
    /// Returns [`ToleranceError`] if `relative` is negative or non-finite.
    pub fn from_relative(relative: S::Scalar) -> Result<Self, ToleranceError> {
        Self::new(S::from_coordinates(S::splat(S::Scalar::zero())), relative)
    }

    fn error(&self, actual: S, expected: S) -> f64 {
        let a = actual.into_coordinates();
        let b = expected.into_coordinates();
        a.as_ref()
            .iter()
            .zip(b.as_ref())
            .zip(self.absolute.as_ref())
            .fold(0.0_f64, |error, ((a, b), abs)| {
                error.max(scaled_error(
                    a.to_f64(),
                    b.to_f64(),
                    abs.to_f64(),
                    self.relative.to_f64(),
                ))
            })
    }

    /// Return the maximum normalized component error between `actual` and `expected` (values `<= 1` pass).
    pub fn scaled_error(&self, actual: S, expected: S) -> S::Scalar {
        S::Scalar::from_f64(self.error(actual, expected))
    }

    /// Return `true` if every coordinate of `actual` and `expected` agrees within this tolerance.
    pub fn is_close(&self, actual: S, expected: S) -> bool {
        self.error(actual, expected) <= 1.0
    }

    /// Absolute tolerance of each coordinate, in the order used by the space.
    #[inline]
    pub fn absolute_si(&self) -> &[S::Scalar] {
        self.absolute.as_ref()
    }

    /// Maximum per-coordinate local error `|err_i| / (abs_i + rel * |reference_i|)`,
    /// scaled to avoid intermediate overflow or underflow.
    pub fn scaled_local_error(&self, err: S, reference: S) -> f64 {
        let e_coords = err.into_coordinates();
        let r_coords = reference.into_coordinates();
        e_coords
            .as_ref()
            .iter()
            .zip(r_coords.as_ref())
            .zip(self.absolute.as_ref())
            .fold(0.0_f64, |max_err, ((e, r), abs)| {
                let e = e.to_f64().abs();
                let r = r.to_f64().abs();
                let abs = abs.to_f64();
                let rel = self.relative.to_f64();
                if !e.is_finite() || !r.is_finite() {
                    return f64::INFINITY;
                }
                if e == 0.0 {
                    return max_err;
                }
                let scale = r.max(e).max(abs);
                let limit = abs / scale + rel * (r / scale);
                let coord_err = if limit == 0.0 {
                    f64::INFINITY
                } else {
                    (e / scale) / limit
                };
                max_err.max(coord_err)
            })
    }
}
