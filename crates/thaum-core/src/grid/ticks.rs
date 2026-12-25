use super::GridError;
use crate::SampleValue;
use broomstick_core::{Arithmetic, Float, Magnitude};

/// How an off-grid coordinate is assigned to an integer tick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Rounding {
    /// Nearest tick, with ties away from the origin.
    #[default]
    Nearest,
    /// Nearest tick, with ties going to the even index.
    NearestEven,
    /// Round down toward negative infinity.
    Floor,
    /// Round up toward positive infinity.
    Ceil,
    /// Discard the fractional part of the signed tick index.
    TowardZero,
}

/// An evenly spaced coordinate system with checked signed tick indices.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::{Grid, Rounding, f64::*};
///
/// let grid = Grid::new(0.01 * millimeter)?;
/// let width = 1.234 * millimeter;
/// assert_eq!(grid.to_ticks(width)?, 123);
/// assert_eq!(grid.round(width)?, grid.from_ticks(123)?);
/// assert_eq!(grid.to_ticks_with(width, Rounding::Ceil)?, 124);
/// # Ok::<_, thaum::GridError>(())
/// ```
///
/// For exact ties in an instrument's scale, keep the input as a reading.
/// Converting to SI first may move a midpoint by a rounding error.
///
/// ```
/// # extern crate thaum_core as thaum;
/// use thaum::{Grid, f64::*};
/// let grid = Grid::new(micrometer.reading(100.0))?;
/// assert_eq!(grid.to_ticks(micrometer.reading(150.0))?, 2);
/// # Ok::<_, thaum::GridError>(())
/// ```
///
/// The default is [`Rounding::Nearest`]. Tick indices must have magnitude
/// below 2^53 and map to distinct coordinates at the stored precision.
/// Use [`Grid::with_origin`] for points such as temperatures.
#[derive(Clone, Copy, Debug)]
pub struct Grid<Q: SampleValue> {
    origin: Q,
    step: Q::Step,
}

const LIMIT: i64 = 1 << 53;

impl<Q: SampleValue<Step = Q>> Grid<Q> {
    /// A zero-based grid with a positive, finite spacing.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::InvalidBounds`] if zero cannot be represented as `Q`,
    /// [`GridError::InvalidStep`] if `step` is not positive and finite,
    /// [`GridError::OutsideDomain`] if tick zero lies outside the domain of `Q`, or
    /// [`GridError::UnresolvedTick`] if tick zero collapses into a neighboring tick.
    pub fn new(step: Q) -> Result<Self, GridError> {
        Self::with_origin(
            Q::try_from_sample(0.0).ok_or(GridError::InvalidBounds)?,
            step,
        )
    }
}

impl<Q: SampleValue> Grid<Q> {
    /// Start tick zero at `origin`. The spacing is a difference, even
    /// when the coordinate is an affine point.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::InvalidBounds`] if `origin` is non-finite,
    /// [`GridError::InvalidStep`] if `step` is not positive and finite,
    /// [`GridError::OutsideDomain`] if tick zero lies outside the domain of `Q`, or
    /// [`GridError::UnresolvedTick`] if tick zero collapses into a neighboring tick.
    pub fn with_origin(origin: Q, step: Q::Step) -> Result<Self, GridError> {
        if !origin.sample_value().is_finite() {
            return Err(GridError::InvalidBounds);
        }
        let width = step.sample_value();
        if !width.is_finite() || width <= 0.0 {
            return Err(GridError::InvalidStep);
        }

        let grid = Self { origin, step };
        grid.from_ticks(0)?;
        Ok(grid)
    }

    /// Coordinate corresponding to tick zero.
    pub fn origin(&self) -> Q {
        self.origin
    }

    /// Positive spacing between adjacent ticks.
    pub fn step(&self) -> Q::Step {
        self.step
    }

    /// Snap `value` to the nearest grid point using [`Rounding::Nearest`].
    ///
    /// # Errors
    ///
    /// Returns [`GridError::InvalidCoordinate`] if `value` is non-finite,
    /// [`GridError::TickOutOfRange`] if the tick index reaches `2^53` in magnitude,
    /// [`GridError::OutsideDomain`] if the snapped point lies outside the domain of `Q`, or
    /// [`GridError::UnresolvedTick`] if the tick collapses into a neighboring tick.
    pub fn round(&self, value: Q) -> Result<Q, GridError> {
        self.round_with(value, Rounding::Nearest)
    }

    /// Snap `value` to a grid point using the specified `rounding` mode.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::InvalidCoordinate`] if `value` is non-finite,
    /// [`GridError::TickOutOfRange`] if the tick index reaches `2^53` in magnitude,
    /// [`GridError::OutsideDomain`] if the snapped point lies outside the domain of `Q`, or
    /// [`GridError::UnresolvedTick`] if the tick collapses into a neighboring tick.
    pub fn round_with(&self, value: Q, rounding: Rounding) -> Result<Q, GridError> {
        self.locate(value, rounding).map(|(_, point)| point)
    }

    /// Map `value` to the nearest tick index using [`Rounding::Nearest`].
    ///
    /// # Errors
    ///
    /// Returns [`GridError::InvalidCoordinate`] if `value` is non-finite,
    /// [`GridError::TickOutOfRange`] if the tick index reaches `2^53` in magnitude,
    /// [`GridError::OutsideDomain`] if the snapped point lies outside the domain of `Q`, or
    /// [`GridError::UnresolvedTick`] if the tick collapses into a neighboring tick.
    pub fn to_ticks(&self, value: Q) -> Result<i64, GridError> {
        self.to_ticks_with(value, Rounding::Nearest)
    }

    /// Map `value` to a signed tick index using the specified `rounding` mode.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::InvalidCoordinate`] if `value` is non-finite,
    /// [`GridError::TickOutOfRange`] if the tick index reaches `2^53` in magnitude,
    /// [`GridError::OutsideDomain`] if the snapped point lies outside the domain of `Q`, or
    /// [`GridError::UnresolvedTick`] if the tick collapses into a neighboring tick.
    pub fn to_ticks_with(&self, value: Q, rounding: Rounding) -> Result<i64, GridError> {
        self.locate(value, rounding).map(|(tick, _)| tick)
    }

    /// Construct a coordinate directly from its index, with a single
    /// multiply-add. Reject collapsed neighbors and out-of-domain points.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::TickOutOfRange`] if `|tick| >= 2^53`,
    /// [`GridError::OutsideDomain`] if the coordinate lies outside the domain of `Q`, or
    /// [`GridError::UnresolvedTick`] if adjacent ticks collapse at this precision.
    pub fn from_ticks(&self, tick: i64) -> Result<Q, GridError> {
        if tick.unsigned_abs() >= LIMIT as u64 {
            return Err(GridError::TickOutOfRange);
        }

        let index = tick as f64;
        let x = self.coordinate(index);
        let point = Q::try_from_sample(x).ok_or(GridError::OutsideDomain { tick })?;
        if Float::round(self.position(x)) != index
            || self.coordinate(index - 1.0) == x
            || self.coordinate(index + 1.0) == x
        {
            return Err(GridError::UnresolvedTick { tick });
        }
        Ok(point)
    }

    fn coordinate(&self, index: f64) -> f64 {
        let x = Arithmetic::mul_add(index, self.step.sample_value(), self.origin.sample_value());
        Q::Precision::from_f64(x).to_f64()
    }

    fn position(&self, x: f64) -> f64 {
        let origin = self.origin.sample_value();
        let width = self.step.sample_value();
        let delta = x - origin;
        if delta.is_finite() {
            delta / width
        } else {
            // Opposite signs can overflow the subtraction even for a short grid.
            x / width - origin / width
        }
    }

    fn locate(&self, value: Q, rounding: Rounding) -> Result<(i64, Q), GridError> {
        let x = value.sample_value();
        if !x.is_finite() {
            return Err(GridError::InvalidCoordinate);
        }

        let position = self.position(x);
        let nearest = match rounding {
            Rounding::NearestEven => Float::round_ties_even(position),
            _ => Float::round(position),
        };
        // Compare in the original precision so a reconstructed tick stays
        // fixed under floor and ceil even if division is off by one ULP.
        let index = match rounding {
            Rounding::Floor if self.coordinate(nearest) > x => nearest - 1.0,
            Rounding::Ceil if self.coordinate(nearest) < x => nearest + 1.0,
            Rounding::TowardZero if nearest > 0.0 && self.coordinate(nearest) > x => nearest - 1.0,
            Rounding::TowardZero if nearest < 0.0 && self.coordinate(nearest) < x => nearest + 1.0,
            _ => nearest,
        };
        if !index.is_finite() || Magnitude::abs(index) >= LIMIT as f64 {
            return Err(GridError::TickOutOfRange);
        }

        let tick = index as i64;
        Ok((tick, self.from_ticks(tick)?))
    }
}
