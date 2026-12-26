//! Certified closed real enclosures with quantity kinds and directed rounding.
//! Use `Enclosure<Q>` with the same quantity types as `thaum`. Enable `linalg`
//! for verified linear solves and `serde` for lossless interval serialization.
#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![deny(unsafe_code)]

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

mod batch;
mod conversion;
pub use batch::{BatchError, add_into, checked_div_into, dot, mul_into, sub_into, sum};
mod functions;
pub use broomstick_interval::Interval;
use broomstick_interval::conversion::{Endpoint, Rounding};
#[cfg(feature = "linalg")]
mod linalg_enclosure;
mod newton;
mod parsing;
pub(crate) mod scale;
pub use functions::EnclosureRoot;
#[cfg(feature = "linalg")]
pub use linalg_enclosure::{
    EnclosureSolveError, KrawczykScalar, krawczyk_solve, krawczyk_solve_fixed,
    krawczyk_solve_with_exec,
};
pub use newton::{
    IntervalNewtonOptions, RootCertification, RootEnclosure, interval_newton, interval_newton_all,
};
mod serialization;
pub mod taylor_model;
use alloc::borrow::ToOwned;
pub use broomstick_interval::EnclosureScalar;
pub use broomstick_interval::TaylorModel as RawTaylorModel;
use core::{
    fmt,
    marker::PhantomData,
    ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign},
};
pub use parsing::BoundsCheck;
pub use scale::{CertifiedUnit, EnclosureUnit};
pub use taylor_model::{
    DimensionlessEnclosure, MultiTaylorDomain, MultiTaylorModel, TrigEnclosure, TypedTaylorModel,
};

/// Quantity coordinates accepted by certified enclosures. Distinct from
/// `Coordinate`: temperature points are supported without becoming linear.
/// Implementers must preserve endpoint bits in both directions. `SI_UNIT` and
/// `KIND` identify canonical coordinates for parsing and lossless serialization.
/// `KIND` must be stable and must not contain the serialization delimiter `;`.
/// Arithmetic used with enclosures must represent the corresponding real
/// operations on these canonical coordinates. Registered `DotProduct`
/// relationships must multiply canonical coordinates; the output kind can
/// differ from scalar `Mul`.
pub trait EnclosureValue: Copy {
    /// Backing floating-point scalar type for interval endpoints.
    type Scalar: EnclosureScalar;
    /// Canonical SI unit expression used when parsing and validating unit scales.
    const SI_UNIT: &'static str;
    /// Stable quantity kind identifier embedded in lossless interval encodings.
    const KIND: &'static str;
    /// Whether values represent affine points (such as temperatures) rather than linear coordinates.
    const IS_POINT: bool = false;
    /// Convert this value into its canonical SI scalar endpoint without altering bits.
    fn into_endpoint(self) -> Self::Scalar;
    /// Reconstruct a typed value from its canonical SI scalar endpoint without altering bits.
    fn from_endpoint(value: Self::Scalar) -> Self;

    /// Resolve a linear endpoint. Unregistered kinds use the dimension of
    /// `SI_UNIT`. Registered quantities also enforce the catalog's named kind.
    ///
    /// # Errors
    ///
    /// Returns [`thaum::ParseQuantityError`] if `SI_UNIT` or `text` cannot be resolved in
    /// `catalog`, or if `text` has an incompatible dimension or named quantity kind.
    fn linear_scale(
        text: &str,
        catalog: Option<&thaum::Catalog>,
    ) -> Result<Option<thaum::exact::Scale>, thaum::ParseQuantityError> {
        let (expected, _) = thaum::exact::resolve(Self::SI_UNIT, None)?;
        let (dimension, scale) = thaum::exact::resolve(text, catalog)?;
        if !expected.accepts_input(dimension) {
            return Err(thaum::ParseQuantityError::DimensionMismatch {
                quantity: Self::KIND,
                si_unit: Self::SI_UNIT,
                units: text.to_owned(),
            });
        }
        Ok(scale)
    }
}

/// A construction, domain, or certified-conversion failure.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum EnclosureError {
    /// A NaN value was supplied as an enclosure endpoint.
    #[error("NaN cannot be an enclosure endpoint")]
    NaN,
    /// The lower bound exceeded the upper bound, or a negative radius was supplied.
    #[error("enclosure bounds are reversed")]
    ReversedBounds,
    /// Certified endpoint ranges overlapped without establishing their exact order.
    #[error("certified endpoint ranges overlap without establishing their order")]
    AmbiguousBounds,
    /// An infinite value was supplied where a finite real point was required.
    #[error("infinity denotes an unbounded direction, not a real point")]
    InfinitePoint,
    /// An operation required a nonempty enclosure, but received an empty one.
    #[error("an empty enclosure has no possible values")]
    Empty,
    /// A nonempty divisor enclosure contained zero.
    #[error("divisor enclosure contains zero")]
    DivisionByZero,
    /// A nonempty enclosure extended outside the domain of an elementary function.
    #[error("nonempty enclosure extends outside the function domain")]
    OutsideDomain,
    /// Arithmetic on infinite endpoints had an indeterminate form.
    #[error("indeterminate arithmetic on infinite endpoints")]
    Indeterminate,
    /// A decimal literal was malformed or exceeded parsing resource limits.
    #[error("invalid decimal or decimal resource limit exceeded")]
    InvalidDecimal,
    /// A serialized enclosure encoding was malformed or had an unexpected kind or precision.
    #[error("unsupported or invalid enclosure encoding")]
    InvalidEncoding,
    /// The requested unit has no supported certified definition or exceeded scale limits.
    #[error("unit has no supported certified definition")]
    UnsupportedConversion,
    /// A certified scale factor was non-finite, non-positive, or unordered.
    #[error("certified scale must be finite, positive, and ordered")]
    InvalidScale,
    /// Underlying unit or quantity parsing failed.
    #[error("{0}")]
    Parse(#[from] thaum::ParseQuantityError),
}

impl From<broomstick_interval::EnclosureError> for EnclosureError {
    fn from(err: broomstick_interval::EnclosureError) -> Self {
        use broomstick_interval::EnclosureError as E;
        match err {
            E::NaN => Self::NaN,
            E::ReversedBounds => Self::ReversedBounds,
            E::InfinitePoint => Self::InfinitePoint,
            E::Empty => Self::Empty,
            E::DivisionByZero => Self::DivisionByZero,
            E::OutsideDomain => Self::OutsideDomain,
            E::Indeterminate => Self::Indeterminate,
            E::InvalidDecimal => Self::InvalidDecimal,
        }
    }
}

/// A closed real set, empty or bounded by finite values or unbounded directions.
/// `point` and `from_bounds` enclose stored binary values. `parse_bounds` encloses
/// exact decimal input and certified physical conversion. No probability model,
/// correlation, ordering, implicit scalar conversion, or solver-field arithmetic
/// is inferred. Repeated variables lose correlation: `[1,2]-[1,2]=[-1,1]`.
///
/// ```
/// use thaum::f64::*;
/// use thaum_interval::{BoundsCheck, Enclosure};
/// let distance = Enclosure::<Length>::parse_bounds("1.99 cm", "2.01 cm")?;
/// let duration = Enclosure::<Time>::parse_bounds("0.9 s", "1.1 s")?;
/// let speed = distance.checked_div(duration)?;
/// assert_eq!(speed.check_bounds("0 m/s", "0.03 m/s")?, BoundsCheck::Within);
/// assert!(speed.in_unit(meter/second)?.contains(0.02));
/// # Ok::<(), thaum_interval::EnclosureError>(())
/// ```
///
/// ```compile_fail
/// use thaum::f64::*;
/// use thaum_interval::Enclosure;
/// let length = Enclosure::point(1.0 * meter).unwrap();
/// let time = Enclosure::point(1.0 * second).unwrap();
/// let _ = length + time;
/// ```
///
/// ```compile_fail
/// use thaum::f64::*;
/// use thaum_interval::Enclosure;
/// let force = Enclosure::point(1.0 * newton).unwrap();
/// let length = Enclosure::point(1.0 * meter).unwrap();
/// let _: Enclosure<Energy> = force * length;
/// ```
///
/// Division has an explicit zero-domain policy and therefore no `/` operator:
/// ```compile_fail
/// use thaum::f64::*;
/// use thaum_interval::Enclosure;
/// let x = Enclosure::point(1.0 * meter).unwrap();
/// let _ = x / x;
/// ```
///
/// Temperature points keep their point/difference rules:
/// ```compile_fail
/// use thaum::f64::*;
/// use thaum_interval::Enclosure;
/// let point = Enclosure::point(celsius.at(20.0)).unwrap();
/// let _ = point + point;
/// ```
///
/// ```compile_fail
/// use thaum_interval::Enclosure;
/// use thaum::RealScalar;
/// fn ordinary_solver<F: RealScalar>(_: F) {}
/// ordinary_solver(Enclosure::point(1.0f64).unwrap());
/// ```
///
/// ```compile_fail
/// use thaum_interval::Enclosure;
/// let single=Enclosure::point(1.0f32 * thaum::f32::meter).unwrap();
/// let double=Enclosure::point(1.0f64 * thaum::f64::meter).unwrap();
/// let _ = single + double;
/// ```
///
/// Assignment preserves the quantity kind, affine rules, and division policy:
/// ```compile_fail
/// use thaum::f64::*;
/// use thaum_interval::Enclosure;
/// let mut velocity = Enclosure::point(1.0 * meter / second).unwrap();
/// velocity *= Enclosure::point(1.0 * second).unwrap();
/// ```
///
/// ```compile_fail
/// use thaum::f64::*;
/// use thaum_interval::Enclosure;
/// let mut point = Enclosure::point(celsius.at(20.0)).unwrap();
/// point += point;
/// ```
///
/// ```compile_fail
/// use thaum_interval::Enclosure;
/// let mut value = Enclosure::point(1.0f64).unwrap();
/// value /= Enclosure::point(2.0f64).unwrap();
/// ```
///
/// Dot products retain their registered physical kind and vector frame:
/// ```compile_fail
/// use thaum::f64::*;
/// use thaum_interval::Enclosure;
/// let force = Vector::from_array([Enclosure::point(1.0 * newton).unwrap()]);
/// let length = Vector::from_array([Enclosure::point(1.0 * meter).unwrap()]);
/// let _: Enclosure<Torque> = force.dot(length);
/// ```
///
/// ```compile_fail
/// use thaum_interval::Enclosure;
/// use thaum::{Vector};
/// struct World;
/// struct Body;
/// let a = Vector::from_array([Enclosure::point(1.0f64).unwrap()]).assert_frame::<World>();
/// let b = Vector::from_array([Enclosure::point(1.0f64).unwrap()]).assert_frame::<Body>();
/// let _ = a.dot(b);
/// ```
#[repr(transparent)]
pub struct Enclosure<Q: EnclosureValue> {
    inner: Interval<Q::Scalar>,
    marker: PhantomData<fn() -> Q>,
}
type StoredBounds<F> = Option<(Endpoint<F>, Endpoint<F>)>;
impl<Q: EnclosureValue> Copy for Enclosure<Q> {}
impl<Q: EnclosureValue> Clone for Enclosure<Q> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<Q: EnclosureValue> PartialEq for Enclosure<Q> {
    fn eq(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}
impl<Q: EnclosureValue> fmt::Debug for Enclosure<Q> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.inner.bounds() {
            None => write!(f, "Enclosure<{}>(empty)", Q::KIND),
            Some((lo, hi)) => {
                if Q::SI_UNIT == "1" {
                    write!(f, "Enclosure<{}>([{lo:?}, {hi:?}])", Q::KIND)
                } else {
                    write!(f, "Enclosure<{}>([{lo:?}, {hi:?}] {})", Q::KIND, Q::SI_UNIT)
                }
            }
        }
    }
}

/// Result of extended IEEE 1788 interval division, returning 0, 1, or 2 disjoint
/// enclosing intervals when the divisor contains zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Split<Q: EnclosureValue> {
    /// No real quotient exists (empty operand or nonzero divided by `[0, 0]`).
    Empty,
    /// A single enclosing interval.
    One(Enclosure<Q>),
    /// Two disjoint enclosing intervals `(lower, upper)`.
    Two(Enclosure<Q>, Enclosure<Q>),
}

impl<Q: EnclosureValue> From<Interval<Q::Scalar>> for Enclosure<Q> {
    #[inline]
    fn from(inner: Interval<Q::Scalar>) -> Self {
        Self::wrap(inner)
    }
}

impl From<Enclosure<f64>> for Interval<f64> {
    #[inline]
    fn from(enclosure: Enclosure<f64>) -> Self {
        enclosure.inner
    }
}

impl From<Enclosure<f32>> for Interval<f32> {
    #[inline]
    fn from(enclosure: Enclosure<f32>) -> Self {
        enclosure.inner
    }
}

impl<Q: EnclosureValue> Enclosure<Q> {
    fn wrap(inner: Interval<Q::Scalar>) -> Self {
        Self {
            inner,
            marker: PhantomData,
        }
    }
    fn raw(bounds: StoredBounds<Q::Scalar>) -> Self {
        Self::wrap(Interval::from_endpoints(bounds).expect("ordered certified endpoints"))
    }
    /// Return the empty enclosure containing no real values.
    pub fn empty() -> Self {
        Self::wrap(Interval::empty())
    }
    /// Return the unbounded enclosure `[-inf, +inf]` containing all finite real values.
    pub fn entire() -> Self {
        Self::wrap(Interval::entire())
    }
    /// Construct an enclosure `[lower, upper]` from stored binary endpoint values.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::NaN`] if either bound is NaN,
    /// [`EnclosureError::ReversedBounds`] if `lower > upper`, or
    /// [`EnclosureError::InfinitePoint`] if both bounds are the same infinity.
    pub fn from_bounds(lower: Q, upper: Q) -> Result<Self, EnclosureError> {
        Ok(Self::wrap(Interval::from_bounds(
            lower.into_endpoint(),
            upper.into_endpoint(),
        )?))
    }
    /// Wrap a raw dimensionless [`Interval`] in canonical SI coordinates of `Q`.
    #[inline]
    pub const fn from_interval(inner: Interval<Q::Scalar>) -> Self {
        Self {
            inner,
            marker: PhantomData,
        }
    }

    /// Unwrap the underlying dimensionless canonical-SI [`Interval`].
    #[inline]
    pub const fn into_inner(self) -> Interval<Q::Scalar> {
        self.inner
    }

    /// Borrow the underlying dimensionless canonical-SI [`Interval`].
    #[inline]
    pub const fn as_interval(&self) -> &Interval<Q::Scalar> {
        &self.inner
    }

    /// Construct `[midpoint - radius, midpoint + radius]` using outward directed
    /// rounding.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::NaN`] if `midpoint` or `radius` is NaN,
    /// [`EnclosureError::InfinitePoint`] if either input is infinite, or
    /// [`EnclosureError::ReversedBounds`] if `radius` is negative.
    pub fn from_midpoint_radius(
        midpoint: Q,
        radius: <Q as Sub>::Output,
    ) -> Result<Self, EnclosureError>
    where
        Q: Sub,
        Q::Output: EnclosureValue<Scalar = Q::Scalar>,
    {
        let mid_pt = Interval::point(midpoint.into_endpoint())?;
        let rad_pt = Interval::point(radius.into_endpoint())?;
        let (mid, _) = mid_pt.endpoints().expect("validated finite point");
        let (rad, _) = rad_pt.endpoints().expect("validated finite point");
        if rad < Endpoint::ZERO {
            return Err(EnclosureError::ReversedBounds);
        }
        let lo = mid.add_round(-rad, Rounding::Down)?;
        let hi = mid.add_round(rad, Rounding::Up)?;
        Ok(Self::wrap(Interval::from_endpoints(Some((lo, hi)))?))
    }

    /// Construct a point enclosure `[value, value]` for a finite stored value.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::NaN`] if `value` is NaN or
    /// [`EnclosureError::InfinitePoint`] if `value` is infinite.
    pub fn point(value: Q) -> Result<Self, EnclosureError> {
        Self::from_bounds(value, value)
    }
    /// Return `true` if the enclosure contains no values.
    pub fn is_empty(self) -> bool {
        self.inner.is_empty()
    }
    /// Return `true` if the enclosure is nonempty and both endpoints are finite.
    pub fn is_bounded(self) -> bool {
        self.inner.is_bounded()
    }
    /// Return `self` if nonempty, or an error if empty.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `self` is empty.
    pub fn require_nonempty(self) -> Result<Self, EnclosureError> {
        Ok(Self::wrap(self.inner.require_nonempty()?))
    }
    /// Endpoints, with infinities indicating rays. Empty sets return `None`.
    /// For outward-rounded decimal output, use [`Self::decimal_bounds`].
    pub fn bounds(self) -> Option<(Q, Q)> {
        self.inner
            .bounds()
            .map(|(a, b)| (Q::from_endpoint(a), Q::from_endpoint(b)))
    }
    /// Lower endpoint, or `None` if the enclosure is empty.
    pub fn lower(self) -> Option<Q> {
        self.inner.lower().map(Q::from_endpoint)
    }
    /// Upper endpoint, or `None` if the enclosure is empty.
    pub fn upper(self) -> Option<Q> {
        self.inner.upper().map(Q::from_endpoint)
    }
    /// Only finite real values can belong to the represented set.
    pub fn contains(self, value: Q) -> bool {
        self.inner.contains(value.into_endpoint())
    }

    /// Return `true` if zero belongs to this linear quantity enclosure.
    pub fn contains_zero(self) -> bool
    where
        Q: thaum::Coordinate<Scalar = <Q as EnclosureValue>::Scalar>,
    {
        self.contains(Q::from_endpoint(
            Endpoint::<<Q as EnclosureValue>::Scalar>::ZERO.to_float(),
        ))
    }

    /// Split a finite nonempty enclosure at its [`midpoint`](Self::midpoint) into
    /// `(lower_half, upper_half)`.
    ///
    /// Returns `None` for empty or unbounded enclosures.
    pub fn bisect(self) -> Option<(Self, Self)> {
        let (lo, hi) = self.bounds()?;
        let mid = self.midpoint()?;

        let left = Self::from_bounds(lo, mid).ok()?;
        let right = Self::from_bounds(mid, hi).ok()?;

        Some((left, right))
    }
    /// Compare the represented sets, including any outward rounding.
    /// Empty is a subset of every set, including itself. For exact decimal
    /// limits, use [`Self::check_bounds`].
    pub fn is_subset_of(self, other: Self) -> bool {
        self.inner.is_subset_of(other.inner)
    }
    /// Return `true` if `self` and `other` share at least one real value.
    pub fn overlaps(self, other: Self) -> bool {
        self.inner.overlaps(other.inner)
    }
    /// Largest enclosure contained in both `self` and `other`, or [`Self::empty`] if disjoint.
    pub fn intersection(self, other: Self) -> Self {
        Self::wrap(self.inner.intersection(other.inner))
    }
    /// Smallest enclosure containing both sets. Empty is the identity.
    pub fn hull(self, other: Self) -> Self {
        Self::wrap(self.inner.hull(other.inner))
    }
    /// An explicit approximation rounded downward from the exact midpoint.
    /// Uses allocation-free integer arithmetic. Unavailable for empty or
    /// unbounded sets; no implicit conversion exists.
    pub fn midpoint(self) -> Option<Q> {
        self.inner.midpoint().map(Q::from_endpoint)
    }
    /// Upward-rounded width in difference quantities. An unbounded set has an
    /// infinite width; an empty set has no width.
    pub fn width(self) -> Option<<Q as Sub>::Output>
    where
        Q: Sub,
        Q::Output: EnclosureValue<Scalar = Q::Scalar>,
    {
        self.inner.width().map(Q::Output::from_endpoint)
    }
    /// Upward-rounded radius `(upper - lower) / 2` without overflowing `upper - lower`.
    /// Empty intervals return `None`; unbounded intervals return `+inf`.
    pub fn radius(self) -> Option<<Q as Sub>::Output>
    where
        Q: Sub,
        Q::Output: EnclosureValue<Scalar = Q::Scalar>,
    {
        self.inner.radius().map(Q::Output::from_endpoint)
    }
    /// Smallest absolute value attained in a linear quantity enclosure (`min {|x| : x ∈ self}`).
    /// Returns `None` if empty.
    pub fn mignitude(self) -> Option<Q>
    where
        Q: thaum::Coordinate<Scalar = <Q as EnclosureValue>::Scalar>,
    {
        self.inner.mignitude().map(Q::from_endpoint)
    }
    /// Largest absolute value attained in a linear quantity enclosure (`max {|x| : x ∈ self}`).
    /// Returns `None` if empty.
    pub fn magnitude(self) -> Option<Q>
    where
        Q: thaum::Coordinate<Scalar = <Q as EnclosureValue>::Scalar>,
    {
        self.inner.magnitude().map(Q::from_endpoint)
    }
    /// Enclosure of `|x|` for `x ∈ self` on linear quantities.
    pub fn abs(self) -> Self
    where
        Q: thaum::Coordinate<Scalar = <Q as EnclosureValue>::Scalar>,
    {
        Self::wrap(self.inner.abs())
    }
    /// Enclosure of `min(x, y)` for `x ∈ self, y ∈ other`.
    pub fn min(self, other: Self) -> Self {
        Self::wrap(self.inner.min(other.inner))
    }
    /// Enclosure of `max(x, y)` for `x ∈ self, y ∈ other`.
    pub fn max(self, other: Self) -> Self {
        Self::wrap(self.inner.max(other.inner))
    }
    /// Enclosure of `self * factor + addend`.
    pub fn mul_add<R, S>(
        self,
        factor: Enclosure<R>,
        addend: Enclosure<S>,
    ) -> Enclosure<<<Q as Mul<R>>::Output as Add<S>>::Output>
    where
        R: EnclosureValue<Scalar = Q::Scalar>,
        S: EnclosureValue<Scalar = Q::Scalar>,
        Q: Mul<R>,
        <Q as Mul<R>>::Output: EnclosureValue<Scalar = Q::Scalar> + Add<S>,
        <<Q as Mul<R>>::Output as Add<S>>::Output: EnclosureValue<Scalar = Q::Scalar>,
    {
        Enclosure::wrap(self.inner.mul_add(factor.inner, addend.inner))
    }
    /// Multiplicative inverse `1 / self`, preserving registered reciprocal kinds
    /// (for example `Enclosure<Resistance>` -> `Enclosure<ElectricalConductance>`).
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::DivisionByZero`] if `self` is nonempty and contains zero.
    #[allow(clippy::type_complexity)]
    pub fn recip(
        self,
    ) -> Result<Enclosure<<<Q as Div<Q>>::Output as Div<Q>>::Output>, EnclosureError>
    where
        Q: Div<Q>,
        <Q as Div<Q>>::Output: thaum::One + Div<Q>,
        <<Q as Div<Q>>::Output as Div<Q>>::Output: EnclosureValue<Scalar = Q::Scalar>,
    {
        Ok(Enclosure::wrap(self.inner.recip()?))
    }
    /// Checked interval division `self / rhs`, preserving the physical quotient kind.
    ///
    /// Empty operands propagate before checking the divisor domain.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::DivisionByZero`] if `rhs` is nonempty and contains zero, or
    /// [`EnclosureError::Indeterminate`] if infinite endpoints produce an indeterminate form.
    pub fn checked_div<R>(self, rhs: Enclosure<R>) -> Result<Enclosure<Q::Output>, EnclosureError>
    where
        R: EnclosureValue<Scalar = Q::Scalar>,
        Q: Div<R>,
        Q::Output: EnclosureValue<Scalar = Q::Scalar>,
    {
        Ok(Enclosure::wrap(self.inner.checked_div(rhs.inner)?))
    }
    /// Extended IEEE 1788 interval division returning 0, 1, or 2 disjoint intervals
    /// when the divisor contains zero.
    pub fn div_split<R>(self, rhs: Enclosure<R>) -> Split<Q::Output>
    where
        R: EnclosureValue<Scalar = Q::Scalar>,
        Q: Div<R>,
        Q::Output: EnclosureValue<Scalar = Q::Scalar>,
    {
        match self.inner.div_split(rhs.inner) {
            broomstick_interval::Split::Empty => Split::Empty,
            broomstick_interval::Split::One(a) => Split::One(Enclosure::wrap(a)),
            broomstick_interval::Split::Two(a, b) => {
                Split::Two(Enclosure::wrap(a), Enclosure::wrap(b))
            }
        }
    }
    /// Enclosure of `sqrt(x^2 + y^2)` without intermediate overflow or underflow.
    pub fn hypot(self, other: Self) -> Self
    where
        Q: thaum::Coordinate<Scalar = <Q as EnclosureValue>::Scalar>,
    {
        Self::wrap(self.inner.hypot(other.inner))
    }
    /// Dependency-aware squaring; tighter than multiplying independent copies
    /// when the input crosses zero. Physical result follows registered `Mul`.
    pub fn square(self) -> Enclosure<Q::Output>
    where
        Q: Mul<Q>,
        Q::Output: EnclosureValue<Scalar = Q::Scalar>,
    {
        Enclosure::wrap(self.inner.square())
    }
}

impl<Q, R> Add<Enclosure<R>> for Enclosure<Q>
where
    Q: EnclosureValue + Add<R>,
    R: EnclosureValue<Scalar = Q::Scalar>,
    Q::Output: EnclosureValue<Scalar = Q::Scalar>,
{
    type Output = Enclosure<Q::Output>;
    fn add(self, rhs: Enclosure<R>) -> Self::Output {
        Enclosure::wrap(self.inner + rhs.inner)
    }
}
impl<Q, R> Sub<Enclosure<R>> for Enclosure<Q>
where
    Q: EnclosureValue + Sub<R>,
    R: EnclosureValue<Scalar = Q::Scalar>,
    Q::Output: EnclosureValue<Scalar = Q::Scalar>,
{
    type Output = Enclosure<Q::Output>;
    fn sub(self, rhs: Enclosure<R>) -> Self::Output {
        Enclosure::wrap(self.inner - rhs.inner)
    }
}
impl<Q, R> Mul<Enclosure<R>> for Enclosure<Q>
where
    Q: EnclosureValue + Mul<R>,
    R: EnclosureValue<Scalar = Q::Scalar>,
    Q::Output: EnclosureValue<Scalar = Q::Scalar>,
{
    type Output = Enclosure<Q::Output>;
    fn mul(self, rhs: Enclosure<R>) -> Self::Output {
        Enclosure::wrap(self.inner * rhs.inner)
    }
}
impl<Q> Neg for Enclosure<Q>
where
    Q: EnclosureValue + Neg,
    Q::Output: EnclosureValue<Scalar = Q::Scalar>,
{
    type Output = Enclosure<Q::Output>;
    fn neg(self) -> Self::Output {
        Enclosure::wrap(-self.inner)
    }
}

impl<Q: EnclosureValue> thaum::VectorFactor for Enclosure<Q> {}
impl<Q: EnclosureValue> thaum::ComplexFactor for Enclosure<Q> {}

macro_rules! assignment {
    ($assign:ident, $method:ident, $operation:ident, $operator:tt) => {
        impl<Q, R> $assign<Enclosure<R>> for Enclosure<Q>
        where
            Q: EnclosureValue + $operation<R, Output = Q>,
            R: EnclosureValue<Scalar = Q::Scalar>,
        {
            fn $method(&mut self, rhs: Enclosure<R>) {
                *self = *self $operator rhs;
            }
        }
    };
}
assignment!(AddAssign, add_assign, Add, +);
assignment!(SubAssign, sub_assign, Sub, -);
assignment!(MulAssign, mul_assign, Mul, *);

impl<Q: EnclosureValue, R, const N: usize, F> Mul<thaum::Vector<R, N, F>> for Enclosure<Q>
where
    Self: Mul<R>,
{
    type Output = thaum::Vector<<Self as Mul<R>>::Output, N, F>;

    fn mul(self, rhs: thaum::Vector<R, N, F>) -> Self::Output {
        rhs.map(|value| self * value)
    }
}

impl<Q: EnclosureValue, R, const ROWS: usize, const COLS: usize> Mul<thaum::Matrix<R, ROWS, COLS>>
    for Enclosure<Q>
where
    Self: Mul<R>,
{
    type Output = thaum::Matrix<<Self as Mul<R>>::Output, ROWS, COLS>;

    fn mul(self, rhs: thaum::Matrix<R, ROWS, COLS>) -> Self::Output {
        rhs.map(|value| self * value)
    }
}

macro_rules! value {
    ($q:ty, $f:ty, $si:literal, $kind:literal) => {
        impl EnclosureValue for $q {
            type Scalar = $f;
            const SI_UNIT: &'static str = $si;
            const KIND: &'static str = $kind;

            fn linear_scale(
                text: &str,
                catalog: Option<&thaum::Catalog>,
            ) -> Result<Option<thaum::exact::Scale>, thaum::ParseQuantityError> {
                thaum::exact::resolve_for::<Self>(text, catalog)
            }

            fn into_endpoint(self) -> $f {
                thaum::Coordinate::into_si(self)
            }
            fn from_endpoint(value: $f) -> Self {
                thaum::Coordinate::from_si(value)
            }
        }
    };
}
macro_rules! root {
    ($squared:ty, $root:ty) => {
        impl EnclosureRoot for $squared {
            type Root = $root;
        }
    };
}
thaum::__thaum_exact_kinds!(value, root);

macro_rules! scalar_value {
    ($f:ident) => {
        impl EnclosureValue for thaum::$f::Temperature {
            type Scalar = $f;
            const SI_UNIT: &'static str = "K";
            const KIND: &'static str = "temperature point";
            const IS_POINT: bool = true;
            fn into_endpoint(self) -> $f {
                self.as_kelvin()
            }
            fn from_endpoint(value: $f) -> Self {
                Self::from_kelvin(value)
            }
        }
        impl EnclosureValue for $f {
            type Scalar = Self;
            const SI_UNIT: &'static str = "1";
            const KIND: &'static str = "scalar";
            fn into_endpoint(self) -> Self {
                self
            }
            fn from_endpoint(value: Self) -> Self {
                value
            }
        }
        impl EnclosureValue for thaum::Number<$f> {
            type Scalar = $f;
            const SI_UNIT: &'static str = "1";
            const KIND: &'static str = "number";
            fn into_endpoint(self) -> $f {
                self.into_inner()
            }
            fn from_endpoint(value: $f) -> Self {
                Self::from_inner(value)
            }
        }
    };
}
scalar_value!(f32);
scalar_value!(f64);

#[cfg(test)]
mod tests {
    use super::*;
    macro_rules! check_unit {
        ($q:ty, $input:literal, $unit:path, $one:literal) => {{
            let bounds = Enclosure::<$q>::parse_bounds($input, $input).unwrap();
            assert!(bounds.in_unit($unit).unwrap().contains($one), "{}", $input);
        }};
    }
    #[test]
    fn exact_si_definitions() {
        thaum::__thaum_check_si!(check_unit);
    }
    #[test]
    fn exact_imperial_definitions() {
        thaum::__thaum_check_imperial!(check_unit);
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}
