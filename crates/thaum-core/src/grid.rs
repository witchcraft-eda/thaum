use broomstick_core::{Float, Magnitude};
use core::iter::FusedIterator;
use core::ops::Sub;

mod integer;
mod ticks;
pub use integer::{DbuScale, IntegerGrid};
pub use ticks::{Grid, Rounding};

/// A span between two adjacent quantity values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval<Q> {
    /// Start point of the interval.
    pub start: Q,
    /// End point of the interval.
    pub end: Q,
    /// Width of the interval (`end - start`).
    pub width: Q,
}

/// A quantity grid has invalid bounds or cannot advance in this precision.
#[derive(Clone, Copy, Debug, thiserror::Error, PartialEq, Eq)]
pub enum GridError {
    /// One or both grid bounds (or the grid origin) are non-finite.
    #[error("grid bounds must be finite")]
    InvalidBounds,
    /// The grid step is not positive and finite.
    #[error("grid step must be positive and finite")]
    InvalidStep,
    /// The range requires more steps than can be indexed exactly.
    #[error("grid has too many steps")]
    TooManySteps,
    /// Adjacent grid points collapsed at the target precision.
    #[error("grid step {index} cannot advance in this precision")]
    UnresolvedStep {
        /// Zero-based index of the step that failed to advance.
        index: usize,
    },
    /// The supplied coordinate is non-finite.
    #[error("grid coordinate must be finite")]
    InvalidCoordinate,
    /// The tick index has magnitude greater than or equal to `2^53`.
    #[error("tick index must be smaller than 2^53 in magnitude")]
    TickOutOfRange,
    /// An integer grid coordinate or tick overflowed the `i64` range.
    #[error("integer grid coordinate or tick is outside the i64 range")]
    IntegerOverflow,
    /// The tick cannot be represented distinctly from its neighbors at this precision.
    #[error("tick {tick} cannot be represented distinctly at this precision")]
    UnresolvedTick {
        /// Signed tick index that collapsed into a neighbor.
        tick: i64,
    },
    /// The tick maps outside the coordinate's valid domain.
    #[error("tick {tick} lies outside the coordinate domain")]
    OutsideDomain {
        /// Signed tick index outside the coordinate domain.
        tick: i64,
    },
}

/// Unit-aware iteration over a range of linear quantities.
///
/// An inclusive range describes its endpoints, not a number of updates:
/// `0 s..=1 s` stepped by `0.1 s` produces ten updates, not eleven.
/// Only full steps are emitted; a non-divisible remainder is left out.
/// Near-grid endpoints are snapped only when the calculated endpoint rounds to
/// the supplied endpoint or an adjacent value in the source precision.
///
/// # Panics
///
/// The convenience methods `steps` and `intervals` panic for non-finite bounds, a non-positive or non-finite step,
/// or a grid whose count or adjacent points cannot be represented reliably.
pub trait QuantityRangeExt: Sized {
    /// Quantity type stepped over by this range.
    type Quantity: Copy + PartialOrd + Sub<Output = Self::Quantity>;

    /// Validate the bounds now and report precision loss at the affected interval.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::InvalidBounds`] if either bound is non-finite,
    /// [`GridError::InvalidStep`] if `width` is not positive and finite, or
    /// [`GridError::TooManySteps`] if the step count cannot be indexed exactly.
    fn try_intervals(
        self,
        width: Self::Quantity,
    ) -> Result<TryIntervals<Self::Quantity>, GridError>;

    /// Iterate over widths with the same checks as [`Self::try_intervals`].
    ///
    /// # Errors
    ///
    /// Returns the same [`GridError`] variants as [`Self::try_intervals`] for
    /// non-finite bounds, a non-positive or non-finite `width`, or too many steps.
    fn try_steps(
        self,
        width: Self::Quantity,
    ) -> Result<impl Iterator<Item = Result<Self::Quantity, GridError>>, GridError> {
        Ok(self.try_intervals(width)?.map(|step| step.map(|i| i.width)))
    }

    /// Iterate over the typed widths of adjacent intervals across the range.
    ///
    /// # Panics
    ///
    /// Panics for invalid bounds, an invalid `width`, too many steps, or an
    /// unresolved step in the quantity's precision.
    fn steps(self, width: Self::Quantity) -> Steps<Self::Quantity>;

    /// Iterate over adjacent [`Interval`]s across the range.
    ///
    /// # Panics
    ///
    /// Panics for invalid bounds, an invalid `width`, too many steps, or an
    /// unresolved step in the quantity's precision.
    fn intervals(self, width: Self::Quantity) -> Intervals<Self::Quantity> {
        self.try_intervals(width).expect("invalid quantity grid").0
    }
}

/// An iterator over adjacent intervals, computed from an integer index.
#[derive(Clone, Debug)]
pub struct Intervals<Q> {
    start: f64,
    end: f64,
    width: f64,
    count: usize,
    index: usize,
    snap_end: bool,
    make_quantity: fn(f64) -> Q,
}

impl<Q> Intervals<Q> {
    pub(crate) fn checked(
        start: f64,
        end: f64,
        width: f64,
        epsilon: f64,
        endpoint_matches: fn(f64, f64) -> bool,
        make_quantity: fn(f64) -> Q,
    ) -> Result<TryIntervals<Q>, GridError> {
        if !start.is_finite() || !end.is_finite() {
            return Err(GridError::InvalidBounds);
        }
        if !width.is_finite() || width <= 0.0 {
            return Err(GridError::InvalidStep);
        }

        let quotient = if end > start {
            let span = end - start;
            if span.is_finite() {
                span / width
            } else {
                end / width - start / width
            }
        } else {
            0.0
        };
        // Integer indices must retain exact identities when converted to f64.
        let max_count = (usize::MAX as f64).min(9_007_199_254_740_991.0);
        if !quotient.is_finite() || quotient >= max_count {
            return Err(GridError::TooManySteps);
        }

        let nearest = Float::round(quotient);
        // Snap only when the calculated endpoint rounds to the supplied endpoint
        // or an adjacent representable value in the source precision. A tolerance
        // proportional to the step count can otherwise consume a real remainder.
        // Also require a near-integer count: at large offsets a short span can
        // be only one ULP, even when it is a substantial fraction of a step.
        let count_tolerance = (8.0 * epsilon * Magnitude::abs(quotient)).min(0.25);
        let step_span = nearest * width;
        let computed_end = if step_span.is_finite() {
            start + step_span
        } else {
            let half = Float::floor(nearest * 0.5);
            (start + half * width) + (nearest - half) * width
        };
        let snap_end = nearest >= 1.0
            && Magnitude::abs(quotient - nearest) <= count_tolerance
            && endpoint_matches(computed_end, end);
        let count = if snap_end {
            nearest
        } else {
            Float::floor(quotient)
        } as usize;

        Ok(TryIntervals(Self {
            start,
            end,
            width,
            count,
            index: 0,
            snap_end,
            make_quantity,
        }))
    }

    fn point(&self, index: usize) -> Q {
        let value = if self.snap_end && index == self.count {
            self.end
        } else {
            let offset = index as f64 * self.width;
            if offset.is_finite() {
                self.start + offset
            } else {
                let half = index / 2;
                (self.start + half as f64 * self.width) + (index - half) as f64 * self.width
            }
        };
        (self.make_quantity)(value)
    }
}

/// A checked interval iterator. It stops after the first unresolved step.
#[derive(Clone, Debug)]
pub struct TryIntervals<Q>(Intervals<Q>);

impl<Q: Copy + PartialOrd + Sub<Output = Q>> Iterator for TryIntervals<Q> {
    type Item = Result<Interval<Q>, GridError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.0.next_checked()
    }
}

impl<Q: Copy + PartialOrd + Sub<Output = Q>> Intervals<Q> {
    fn next_checked(&mut self) -> Option<Result<Interval<Q>, GridError>> {
        if self.index == self.count {
            return None;
        }

        let start = self.point(self.index);
        let end = self.point(self.index + 1);
        let index = self.index;
        if end.partial_cmp(&start) != Some(core::cmp::Ordering::Greater) {
            self.index = self.count;
            return Some(Err(GridError::UnresolvedStep { index }));
        }

        self.index += 1;
        Some(Ok(Interval {
            start,
            end,
            width: end - start,
        }))
    }
}

impl<Q: Copy + PartialOrd + Sub<Output = Q>> Iterator for Intervals<Q> {
    type Item = Interval<Q>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_checked()
            .map(|item| item.expect("grid step is too small to advance this quantity"))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.count - self.index;
        (remaining, Some(remaining))
    }
}

impl<Q: Copy + PartialOrd + Sub<Output = Q>> ExactSizeIterator for Intervals<Q> {}
impl<Q: Copy + PartialOrd + Sub<Output = Q>> FusedIterator for Intervals<Q> {}

/// An iterator yielding the typed widths of adjacent intervals.
#[derive(Clone, Debug)]
pub struct Steps<Q> {
    pub(crate) intervals: Intervals<Q>,
}

impl<Q: Copy + PartialOrd + Sub<Output = Q>> Iterator for Steps<Q> {
    type Item = Q;

    fn next(&mut self) -> Option<Q> {
        self.intervals.next().map(|interval| interval.width)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.intervals.size_hint()
    }
}

impl<Q: Copy + PartialOrd + Sub<Output = Q>> ExactSizeIterator for Steps<Q> {}
impl<Q: Copy + PartialOrd + Sub<Output = Q>> FusedIterator for Steps<Q> {}
