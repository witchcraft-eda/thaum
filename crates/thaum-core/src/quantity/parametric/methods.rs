use core::ops::{Range, RangeBounds, RangeInclusive};

use broomstick_core::{Elementary, Float, Magnitude};

use super::{KindOutput, LinearKind, MulKind, Quantity, ScalarMul, SqrtKind};
use crate::unit::UnitSpec;
use crate::{
    Accumulable, Coordinate, DisplayIn, DisplaySi, DisplayUnit, FloatClassification, Number,
    RealScalar, SumAlgorithm, Unit,
};

// ── Generic Float Coordinate & Convenience Methods ───────────────────────────

impl<K: LinearKind, F: RealScalar> broomstick_core::Coordinate for Quantity<K, F> {
    type Repr = F;

    #[inline(always)]
    fn into_scalar(self) -> F {
        self.0
    }

    #[inline(always)]
    fn from_scalar(value: F) -> Self {
        Self::from_repr(value)
    }
}

impl<K: LinearKind, F: RealScalar> Coordinate for Quantity<K, F> {
    type Scalar = F;

    #[inline(always)]
    fn raw_coordinate_slice(
        values: &[Self],
    ) -> Option<crate::physical_quantity::RawSampleSlice<'_>> {
        crate::physical_quantity::quantity_sample_slice(values)
    }
}

impl<K: LinearKind, F: RealScalar> FloatClassification for Quantity<K, F> {
    #[inline]
    fn is_finite(&self) -> bool {
        broomstick_core::Arithmetic::is_finite(self.0)
    }

    #[inline]
    fn is_nan(&self) -> bool {
        Float::is_nan(self.0)
    }

    #[inline]
    fn is_infinite(&self) -> bool {
        Float::is_infinite(self.0)
    }
}

impl<K: LinearKind, F: RealScalar> Accumulable for Quantity<K, F> {
    type Total = Self;
    type State<A: SumAlgorithm> = A::State<F>;

    fn start<A: SumAlgorithm>() -> Self::State<A> {
        A::start::<F>()
    }

    fn accumulate<A: SumAlgorithm>(&self, state: &mut Self::State<A>) {
        A::add::<F>(state, self.0);
    }

    fn merge<A: SumAlgorithm>(state: &mut Self::State<A>, other: Self::State<A>) {
        A::merge::<F>(state, other);
    }

    fn finish<A: SumAlgorithm>(state: Self::State<A>) -> Self {
        Self::from_repr(A::total::<F>(state))
    }
}

crate::accumulation::default_sum!([K: LinearKind, F: RealScalar] Quantity<K, F>);

impl<K: LinearKind, F: RealScalar> Quantity<K, F> {
    #[cfg(feature = "alloc")]
    pub(crate) fn from_parsed_si(value: f64) -> Result<Self, crate::ParseQuantityError> {
        let stored = F::from_f64(value);
        if !broomstick_core::Arithmetic::is_finite(stored)
            || (value != 0.0 && stored.to_f64() == 0.0)
        {
            return Err(crate::ParseQuantityError::new(
                "quantity is outside the representable range",
            ));
        }
        Ok(Self::from_repr(stored))
    }

    /// Whether the stored value is finite (neither NaN nor infinite).
    #[must_use]
    #[inline]
    pub fn is_finite(self) -> bool {
        broomstick_core::Arithmetic::is_finite(self.0)
    }

    /// Whether the stored value is NaN.
    #[must_use]
    #[inline]
    pub fn is_nan(self) -> bool {
        Float::is_nan(self.0)
    }

    /// Whether the stored value is positive or negative infinity.
    #[must_use]
    #[inline]
    pub fn is_infinite(self) -> bool {
        Float::is_infinite(self.0)
    }

    /// Dimensionless sign (`+1`, `-1`, or `NaN` for `NaN`), matching IEEE-754 `signum`.
    #[must_use]
    #[inline]
    pub fn signum(self) -> Number<F> {
        Number::from_inner(Float::signum(self.0))
    }

    /// Relative difference `|self - other| / max(|self|, |other|)`, returning `0` when both are zero.
    #[must_use]
    #[inline]
    pub fn rel_diff(self, other: Self) -> Number<F> {
        let denom = Magnitude::abs(self.0).max(Magnitude::abs(other.0));
        if denom == F::ZERO {
            Number::from_inner(F::ZERO)
        } else {
            Number::from_inner(Magnitude::abs(self.0 - other.0) / denom)
        }
    }

    /// Overflow-safe Euclidean magnitude `sqrt(self^2 + other^2)` in the same quantity kind.
    #[must_use]
    #[inline]
    pub fn hypot(self, other: Self) -> Self {
        Self::from_repr(Float::hypot(self.0, other.0))
    }

    /// The smaller quantity, following the backing float's `min` behavior.
    #[must_use]
    #[inline]
    pub fn min(self, other: Self) -> Self {
        Self::from_repr(Float::min(self.0, other.0))
    }

    /// The larger quantity, following the backing float's `max` behavior.
    #[must_use]
    #[inline]
    pub fn max(self, other: Self) -> Self {
        Self::from_repr(Float::max(self.0, other.0))
    }

    /// Limit this value to inclusive bounds of the same quantity kind.
    ///
    /// # Panics
    /// Panics when `lower > upper` or either bound is NaN.
    #[must_use]
    #[inline]
    pub fn clamp(self, lower: Self, upper: Self) -> Self {
        Self::from_repr(Float::clamp(self.0, lower.0, upper.0))
    }

    /// Checked clamp returning `None` when `lower > upper` or either bound is NaN.
    #[must_use]
    #[inline]
    pub fn try_clamp(self, lower: Self, upper: Self) -> Option<Self> {
        if lower <= upper {
            Some(Self::from_repr(Float::clamp(self.0, lower.0, upper.0)))
        } else {
            None
        }
    }

    /// Extract the numeric value in a compatible measurement unit.
    #[must_use]
    #[inline(always)]
    pub fn in_unit<P>(self, unit: Unit<Quantity<K, P>, impl UnitSpec>) -> F {
        F::from_f64(unit.scale_from_si(self.0.to_f64()))
    }

    /// Require named units to match this physical kind.
    ///
    /// # Errors
    ///
    /// Returns `ParseQuantityError` if `text` cannot be parsed, specifies
    /// incompatible physical dimensions or a different nominal kind, or
    /// overflows the representable range.
    #[cfg(feature = "alloc")]
    pub fn parse_strict(text: &str) -> Result<Self, crate::ParseQuantityError>
    where
        Self: core::str::FromStr<Err = crate::ParseQuantityError>,
    {
        text.parse()
    }

    /// Format in a named, compound or borrowed custom unit.
    #[must_use]
    #[inline]
    pub fn display_in<P, S: UnitSpec + DisplayUnit>(
        self,
        unit: impl Into<Unit<Quantity<K, P>, S>>,
    ) -> DisplayIn<S> {
        let unit = unit.into();
        DisplayIn::new(unit.scale_from_si(self.0.to_f64()), unit.spec)
    }

    /// Format using an explicit label supplied by the caller.
    #[must_use]
    #[inline]
    pub fn display_in_as<P>(
        self,
        unit: Unit<Quantity<K, P>, impl UnitSpec>,
        symbol: &str,
    ) -> DisplayIn<&str> {
        DisplayIn::new(unit.scale_from_si(self.0.to_f64()), symbol)
    }

    /// Format this quantity using its canonical SI symbol with automatic engineering prefix selection.
    #[must_use]
    #[inline]
    pub fn display_si(self) -> DisplaySi {
        DisplaySi::new(self.0.to_f64(), K::DISPLAY_SYMBOL)
    }

    /// Format this quantity in the supplied coherent SI symbol with automatic prefix selection.
    #[must_use]
    #[inline]
    pub fn display_si_as(self, base_symbol: &'static str) -> DisplaySi {
        DisplaySi::new(self.0.to_f64(), base_symbol)
    }

    /// Format this quantity using a configurable [`crate::DisplayStyle`] (Unicode SI, ASCII, SPICE, or LaTeX).
    #[must_use]
    #[inline]
    pub fn display_with(self, style: crate::DisplayStyle) -> crate::DisplayWith<'static> {
        crate::DisplayWith::new(self.0.to_f64(), K::DISPLAY_SYMBOL, style)
    }

    /// Check explicit inclusive, exclusive, or one-sided bounds.
    ///
    /// # Errors
    ///
    /// Returns `RangeError` if `self` is `NaN` or lies outside `range`.
    pub fn ensure_within(
        self,
        range: impl RangeBounds<Self>,
    ) -> Result<(), crate::RangeError<Self>> {
        crate::validation::ensure_within(self, range)
    }

    /// Check the inclusive interval from zero to `maximum`.
    ///
    /// # Errors
    ///
    /// Returns `RangeError` if `self` is `NaN`, negative, or greater than `maximum`.
    pub fn ensure_between_zero_and(self, maximum: Self) -> Result<(), crate::RangeError<Self>> {
        self.ensure_within(Self::ZERO..=maximum)
    }
}

impl<K, R> Quantity<K, R>
where
    K: MulKind<K>,
    K::Output: KindOutput<R>,
    R: ScalarMul + Copy,
{
    /// Square this quantity (`self * self`), preserving the registered squared kind.
    #[must_use]
    #[inline(always)]
    pub fn sq(self) -> <K::Output as KindOutput<R>>::Value {
        self * self
    }
}

impl<K: SqrtKind, R: Elementary> Quantity<K, R> {
    /// Principal square root returning the registered root quantity kind.
    #[must_use]
    #[inline(always)]
    pub fn sqrt(self) -> Quantity<K::Output, R> {
        Quantity::from_repr(Elementary::sqrt(self.0))
    }
}

// ── Grid / Range Iteration ───────────────────────────────────────────────────

impl<K: LinearKind, F: RealScalar> crate::QuantityRangeExt for RangeInclusive<Quantity<K, F>> {
    type Quantity = Quantity<K, F>;

    fn steps(self, width: Quantity<K, F>) -> crate::Steps<Quantity<K, F>> {
        crate::Steps {
            intervals: self.intervals(width),
        }
    }

    fn try_intervals(
        self,
        width: Quantity<K, F>,
    ) -> Result<crate::TryIntervals<Quantity<K, F>>, crate::GridError> {
        let (start, end) = self.into_inner();
        crate::Intervals::checked(
            start.0.to_f64(),
            end.0.to_f64(),
            width.0.to_f64(),
            F::EPSILON.to_f64(),
            |computed, end| {
                let computed = F::from_f64(computed);
                let end = F::from_f64(end);
                broomstick_core::Arithmetic::is_finite(computed)
                    && (computed == end
                        || computed == end.next_float()
                        || computed == end.previous_float())
            },
            |value| Quantity::from_repr(F::from_f64(value)),
        )
    }
}

impl<K: LinearKind, F: RealScalar> crate::QuantityRangeExt for Range<Quantity<K, F>> {
    type Quantity = Quantity<K, F>;

    fn steps(self, width: Quantity<K, F>) -> crate::Steps<Quantity<K, F>> {
        crate::Steps {
            intervals: self.intervals(width),
        }
    }

    fn try_intervals(
        self,
        width: Quantity<K, F>,
    ) -> Result<crate::TryIntervals<Quantity<K, F>>, crate::GridError> {
        (self.start..=self.end).try_intervals(width)
    }
}

// ── Model / Autodiff Hooks (replaces 272+ macro expansions) ──────────────────

#[cfg(feature = "model")]
impl<K: LinearKind, F: RealScalar> crate::QuantitySpace for Quantity<K, F> {
    type Scalar = F;
    type Array<T: Copy> = [T; 1];
    const DIMENSION: usize = 1;

    fn splat<T: Copy>(value: T) -> Self::Array<T> {
        [value]
    }
    fn into_coordinates(self) -> Self::Array<Self::Scalar> {
        [self.0]
    }
    fn from_coordinates(values: Self::Array<Self::Scalar>) -> Self {
        Self::from_repr(values[0])
    }
}

#[cfg(feature = "autodiff")]
impl<K: LinearKind, F: RealScalar> crate::differentiation::UnitOperand for Quantity<K, F> {
    type Value = Self;

    fn unit_operand(self) -> Self {
        self
    }
}

#[cfg(feature = "autodiff")]
impl<K: LinearKind, R, D> crate::differentiation::DualResult<D> for Quantity<K, R> {
    type Output = crate::differentiation::Dual<Self, D>;

    fn with_tangent(self, tangent: D) -> Self::Output {
        crate::differentiation::Dual::new(self, tangent)
    }
}

#[cfg(feature = "autodiff")]
impl<K: LinearKind, R> crate::differentiation::NumberTangent for Quantity<K, R> {
    type Inner = Self;

    fn number_tangent(self) -> Self {
        self
    }
}

#[cfg(feature = "autodiff")]
impl<K: LinearKind, F: RealScalar> crate::differentiation::DifferentiableSpace for Quantity<K, F> {
    type Seeded = crate::differentiation::Dual<Self, Self>;

    fn seed(self, direction: Self) -> Self::Seeded {
        crate::differentiation::Dual::new(self, direction)
    }
}

// ── Custom Nominal Quantity Macro ────────────────────────────────────────────
