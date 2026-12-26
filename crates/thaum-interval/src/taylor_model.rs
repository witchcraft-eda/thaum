//! Certified typed univariate and multivariate Taylor Models.
//!
//! Taylor Models eliminate the classic interval dependency problem while
//! preserving compile-time physical quantity kinds and outward-rounded
//! mathematical certification:
//!
//! - [`TypedTaylorModel`] wraps [`RawTaylorModel`](broomstick_interval::TaylorModel)
//!   with typed input domain `Enclosure<X>` and typed output kind `Y` over
//!   normalized $t \in [-1, 1]$ up to polynomial degree `N - 1`.
//! - [`MultiTaylorModel`] implements a stack-allocated, `#![no_std]`
//!   2nd-order multivariate certified Taylor Model over $t \in [-1, 1]^V$ for
//!   worst-case corner analysis (WCA) across `V` independent physical
//!   parameters that may each carry a distinct unit.
//!
//! Pure `#![no_std]` with `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use core::fmt;
use core::marker::PhantomData;
use core::ops::{Add, Div, Mul, Neg, Sub};

use broomstick_interval::TaylorModel as RawTaylorModel;
use broomstick_interval::conversion::Endpoint;

use crate::{Enclosure, EnclosureError, EnclosureRoot, EnclosureScalar, EnclosureValue, Interval};

mod sealed {
    pub trait Sealed {}
}

/// Sealed helper trait for dimensionless quantities accepted by transcendental
/// and integer-power Taylor Model operations (`powi`, `exp`, `ln`).
pub trait DimensionlessEnclosure: EnclosureValue + sealed::Sealed {}

/// Sealed helper trait for quantities accepted by trigonometric Taylor Model
/// operations (`sin`, `cos`): dimensionless values and typed angles.
pub trait TrigEnclosure: EnclosureValue + sealed::Sealed {
    /// Dimensionless output quantity produced by `sin` and `cos`.
    type Output: EnclosureValue<Scalar = Self::Scalar>;
}

macro_rules! impl_dimensionless_enclosure {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}

            impl DimensionlessEnclosure for $ty {}

            impl TrigEnclosure for $ty {
                type Output = Self;
            }
        )+
    };
}

impl_dimensionless_enclosure!(
    f32,
    f64,
    thaum::Number<f32>,
    thaum::Number<f64>,
    thaum::f32::Ratio,
    thaum::f64::Ratio,
);

impl sealed::Sealed for thaum::f32::Angle {}

impl TrigEnclosure for thaum::f32::Angle {
    type Output = thaum::Number<f32>;
}

impl sealed::Sealed for thaum::f64::Angle {}

impl TrigEnclosure for thaum::f64::Angle {
    type Output = thaum::Number<f64>;
}

// ── Shared Interval Helpers ──────────────────────────────────────────────────

#[inline]
fn zero_scalar<F: EnclosureScalar>() -> F {
    Interval::<F>::ZERO.upper().unwrap()
}

#[inline]
fn unit_interval<F: EnclosureScalar>() -> Interval<F> {
    (-Interval::ONE).hull(Interval::ONE)
}

#[inline]
fn unit_square_interval<F: EnclosureScalar>() -> Interval<F> {
    Interval::ZERO.hull(Interval::ONE)
}

#[inline]
fn point_or_entire<F: EnclosureScalar>(value: F) -> Interval<F> {
    Interval::point(value).unwrap_or_else(|_| Interval::entire())
}

#[inline]
fn neg_scalar<F: EnclosureScalar>(value: F) -> F {
    let neg_iv = -point_or_entire(value);
    neg_iv.lower().unwrap_or_else(zero_scalar)
}

#[inline]
fn is_zero_scalar<F: EnclosureScalar>(value: F) -> bool {
    Endpoint::from_float(value).is_zero()
}

#[inline]
fn is_point_interval<F: EnclosureScalar>(iv: Interval<F>) -> bool {
    iv.endpoints().is_some_and(|(lo, hi)| lo == hi)
}

#[inline]
fn scalar_eq<F: EnclosureScalar>(a: F, b: F) -> bool {
    match (Interval::point(a), Interval::point(b)) {
        (Ok(ia), Ok(ib)) => ia == ib,
        _ => false,
    }
}

/// Split an interval coefficient `iv` into a finite midpoint `c` and a certified
/// residual `delta = iv - point(c)` satisfying `iv ⊆ c + delta`.
#[inline]
fn split_coeff<F: EnclosureScalar>(iv: Interval<F>) -> (F, Interval<F>) {
    if let Some(mid) = iv.midpoint()
        && let Ok(pt) = Interval::point(mid)
    {
        return (mid, iv - pt);
    }

    (zero_scalar(), iv)
}

/// Convert a small non-negative integer `n` into an exact singleton `Interval<F>`.
#[inline]
fn int_interval<F: EnclosureScalar>(n: usize) -> Interval<F> {
    let mut acc = Interval::<F>::ZERO;
    let mut base = Interval::<F>::ONE;
    let mut k = n;

    while k > 0 {
        if k & 1 == 1 {
            acc += base;
        }

        k >>= 1;

        if k > 0 {
            base += base;
        }
    }

    acc
}

fn domain_center_and_radius<F: EnclosureScalar>(
    domain: Interval<F>,
) -> Result<(Interval<F>, Interval<F>, F), EnclosureError> {
    if domain.is_empty() {
        return Err(EnclosureError::Empty);
    }

    if !domain.is_bounded() {
        return Err(EnclosureError::OutsideDomain);
    }

    let mid = domain.midpoint().ok_or(EnclosureError::OutsideDomain)?;
    let mid_iv = Interval::point(mid)?;
    let centered = domain - mid_iv;
    let radius = centered.magnitude().ok_or(EnclosureError::OutsideDomain)?;
    let radius_iv = Interval::point(radius).map_err(|_| EnclosureError::OutsideDomain)?;

    Ok((mid_iv, radius_iv, radius))
}

fn normalize_subinterval<F: EnclosureScalar>(
    domain: Interval<F>,
    sub: Interval<F>,
) -> Result<Interval<F>, EnclosureError> {
    let (mid_iv, radius_iv, _) = domain_center_and_radius(domain)?;

    if radius_iv.contains_zero() {
        return Ok(Interval::ZERO);
    }

    let unit = unit_interval::<F>();
    let t_raw = (sub - mid_iv).checked_div(radius_iv)?;
    let t_clamped = t_raw.intersection(unit);

    if t_clamped.is_empty() {
        return Err(EnclosureError::OutsideDomain);
    }

    Ok(t_clamped)
}

// ── Univariate Certified Typed Taylor Model ──────────────────────────────────

enum MergedDomain<X: EnclosureValue> {
    Compatible(Option<Enclosure<X>>),
    Mismatch,
}

fn merge_domains<X: EnclosureValue>(
    lhs: Option<Enclosure<X>>,
    rhs: Option<Enclosure<X>>,
) -> MergedDomain<X> {
    match (lhs, rhs) {
        (Some(d1), Some(d2)) if d1 == d2 => MergedDomain::Compatible(Some(d1)),
        (Some(d), None) | (None, Some(d)) => MergedDomain::Compatible(Some(d)),
        (None, None) => MergedDomain::Compatible(None),
        (Some(_), Some(_)) => MergedDomain::Mismatch,
    }
}

/// Univariate certified typed Taylor Model mapping an input quantity `X` over
/// an optional bounded domain `Enclosure<X>` to an output quantity `Y`, storing
/// `N` polynomial coefficients (degree at most `N - 1`) plus an outward-rounded
/// remainder interval.
///
/// Domain-independent constants carry `domain() == None` and combine seamlessly
/// with active models over any domain `Some(d)`. Combining two active models
/// over identical domains preserves exact dependency cancellation (`x - x == 0`).
///
/// ```
/// use thaum::f64::*;
/// use thaum_interval::{Enclosure, TypedTaylorModel};
///
/// let r2_dom = Enclosure::from_bounds(950.0 * ohm, 1050.0 * ohm)?;
/// let r2 = TypedTaylorModel::<Resistance, Resistance, 6>::variable(r2_dom)?;
/// let r1 = TypedTaylorModel::<Resistance, Resistance, 6>::constant(500.0 * ohm)?;
/// let v_in = TypedTaylorModel::<Resistance, Voltage, 6>::constant(10.0 * volt)?;
///
/// let v_out: TypedTaylorModel<Resistance, Voltage, 6> = v_in * r2.checked_div(r1 + r2)?;
/// assert!(v_out.enclosure().contains((10.0 * 1000.0 / 1500.0) * volt));
/// # Ok::<(), thaum_interval::EnclosureError>(())
/// ```
///
/// Physical output kinds are enforced at compile time:
///
/// ```compile_fail
/// use thaum::f64::*;
/// use thaum_interval::{Enclosure, TypedTaylorModel};
///
/// let dom = Enclosure::from_bounds(1.0 * meter, 2.0 * meter).unwrap();
/// let len = TypedTaylorModel::<Length, Length, 5>::variable(dom).unwrap();
/// let dur = TypedTaylorModel::<Length, Time, 5>::constant(1.0 * second).unwrap();
/// let _ = len + dur;
/// ```
#[must_use]
pub struct TypedTaylorModel<
    X: EnclosureValue,
    Y: EnclosureValue<Scalar = X::Scalar>,
    const N: usize,
> {
    inner: RawTaylorModel<X::Scalar, N>,
    domain: Option<Enclosure<X>>,
    _output: PhantomData<fn(X) -> Y>,
}

impl<X, Y, const N: usize> Copy for TypedTaylorModel<X, Y, N>
where
    X: EnclosureValue,
    Y: EnclosureValue<Scalar = X::Scalar>,
{
}

impl<X, Y, const N: usize> Clone for TypedTaylorModel<X, Y, N>
where
    X: EnclosureValue,
    Y: EnclosureValue<Scalar = X::Scalar>,
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<X, Y, const N: usize> PartialEq for TypedTaylorModel<X, Y, N>
where
    X: EnclosureValue,
    Y: EnclosureValue<Scalar = X::Scalar>,
{
    fn eq(&self, other: &Self) -> bool {
        self.domain == other.domain
            && self.inner.remainder() == other.inner.remainder()
            && self
                .inner
                .coeffs()
                .iter()
                .zip(other.inner.coeffs().iter())
                .all(|(&a, &b)| scalar_eq(a, b))
    }
}

impl<X, Y, const N: usize> fmt::Debug for TypedTaylorModel<X, Y, N>
where
    X: EnclosureValue,
    Y: EnclosureValue<Scalar = X::Scalar>,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TypedTaylorModel")
            .field("input_kind", &X::KIND)
            .field("output_kind", &Y::KIND)
            .field("domain", &self.domain)
            .field("inner", &self.inner)
            .finish()
    }
}

impl<X: EnclosureValue, const N: usize> TypedTaylorModel<X, X, N> {
    /// Construct the identity variable $x(t) = m + r t$ over a bounded,
    /// nonempty physical domain `domain`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `domain` is empty or
    /// [`EnclosureError::OutsideDomain`] if `domain` is unbounded or its
    /// half-width overflows the scalar representation.
    pub fn variable(domain: Enclosure<X>) -> Result<Self, EnclosureError> {
        let inner = RawTaylorModel::variable(domain.into_inner())?;

        Ok(Self::from_raw(inner, Some(domain)))
    }
}

impl<X, Y, const N: usize> TypedTaylorModel<X, Y, N>
where
    X: EnclosureValue,
    Y: EnclosureValue<Scalar = X::Scalar>,
{
    /// Construct a domain-independent certified constant model from a finite
    /// physical value (`domain() == None`).
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::NaN`] if `value` is NaN or
    /// [`EnclosureError::InfinitePoint`] if `value` is infinite.
    pub fn constant(value: Y) -> Result<Self, EnclosureError> {
        let inner = RawTaylorModel::constant(value.into_endpoint())?;

        Ok(Self::from_raw(inner, None))
    }

    /// Construct a certified constant model explicitly bound to a bounded,
    /// nonempty physical `domain` (for example so it can be integrated).
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `domain` is empty,
    /// [`EnclosureError::OutsideDomain`] if `domain` is unbounded or its
    /// half-width overflows, or [`EnclosureError::NaN`] /
    /// [`EnclosureError::InfinitePoint`] if `value` is non-finite.
    pub fn constant_on(value: Y, domain: Enclosure<X>) -> Result<Self, EnclosureError> {
        let _ = domain_center_and_radius(domain.into_inner())?;
        let inner = RawTaylorModel::constant(value.into_endpoint())?;

        Ok(Self::from_raw(inner, Some(domain)))
    }

    /// Construct a domain-independent constant model enclosing an arbitrary
    /// physical [`Enclosure`] (`domain() == None`).
    pub fn from_enclosure(enclosure: Enclosure<Y>) -> Self {
        Self::from_raw(RawTaylorModel::from_interval(enclosure.into_inner()), None)
    }

    /// Wrap a raw canonical-SI [`RawTaylorModel`] with an optional typed domain.
    #[inline]
    pub const fn from_raw(
        inner: RawTaylorModel<X::Scalar, N>,
        domain: Option<Enclosure<X>>,
    ) -> Self {
        Self {
            inner,
            domain,
            _output: PhantomData,
        }
    }

    /// Active input domain `Some(domain)`, or `None` for domain-independent constants.
    #[inline]
    #[must_use]
    pub const fn domain(&self) -> Option<Enclosure<X>> {
        self.domain
    }

    /// Borrow the underlying raw canonical-SI Taylor Model.
    #[inline]
    #[must_use]
    pub const fn raw(&self) -> &RawTaylorModel<X::Scalar, N> {
        &self.inner
    }

    /// Polynomial coefficients `[c_0, c_1, ..., c_{N-1}]` in canonical SI units
    /// over normalized parameter $t \in [-1, 1]$.
    #[inline]
    #[must_use]
    pub const fn coeffs(&self) -> &[X::Scalar; N] {
        self.inner.coeffs()
    }

    /// Certified outward-rounded remainder interval $I_{\mathrm{rem}}$ in
    /// canonical SI units.
    #[inline]
    pub const fn remainder_interval(&self) -> Interval<X::Scalar> {
        self.inner.remainder()
    }

    /// Certified range enclosure over the full domain ($t \in [-1, 1]$).
    #[inline]
    pub fn enclosure(&self) -> Enclosure<Y> {
        Enclosure::from_interval(self.inner.enclosure())
    }

    /// Tighter certified range enclosure obtained by subdividing $t \in [-1, 1]$
    /// into `subdivisions` equal subintervals (`subdivisions >= 1`).
    #[inline]
    pub fn enclosure_subdivided(&self, subdivisions: usize) -> Enclosure<Y> {
        Enclosure::from_interval(self.inner.enclosure_subdivided(subdivisions))
    }

    /// Certified point evaluation at a physical input value `x`.
    ///
    /// For domain-independent constant models (`domain() == None`), validates
    /// that `x` is finite and returns [`Self::enclosure`].
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::NaN`] or [`EnclosureError::InfinitePoint`] if
    /// `x` is non-finite, or [`EnclosureError::OutsideDomain`] if `x` lies
    /// outside the model's active domain.
    pub fn eval_at(&self, x: X) -> Result<Enclosure<Y>, EnclosureError> {
        let x_iv = Interval::point(x.into_endpoint())?;

        let Some(domain) = self.domain else {
            return Ok(self.enclosure());
        };

        if !domain.contains(x) {
            return Err(EnclosureError::OutsideDomain);
        }

        let t = normalize_subinterval(domain.into_inner(), x_iv)?;
        let evaluated = self
            .inner
            .eval_interval(t)
            .intersection(self.inner.enclosure());

        Ok(Enclosure::from_interval(evaluated))
    }

    /// Certified evaluation over a physical sub-enclosure `sub_domain`.
    ///
    /// An empty `sub_domain` returns [`Enclosure::empty`]. For domain-independent
    /// constant models (`domain() == None`), any nonempty `sub_domain` returns
    /// [`Self::enclosure`].
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if `sub_domain` is not a
    /// subset of the model's active domain.
    pub fn eval_enclosure(&self, sub_domain: Enclosure<X>) -> Result<Enclosure<Y>, EnclosureError> {
        if sub_domain.is_empty() {
            return Ok(Enclosure::empty());
        }

        let Some(domain) = self.domain else {
            return Ok(self.enclosure());
        };

        if !sub_domain.is_subset_of(domain) {
            return Err(EnclosureError::OutsideDomain);
        }

        let t_sub = normalize_subinterval(domain.into_inner(), sub_domain.into_inner())?;
        let evaluated = self
            .inner
            .eval_interval(t_sub)
            .intersection(self.inner.enclosure());

        Ok(Enclosure::from_interval(evaluated))
    }

    /// Strict addition that requires compatible domains instead of falling back
    /// to an interval enclosure on domain mismatch.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if both operands have active
    /// domains that differ.
    pub fn try_add<R>(
        self,
        rhs: TypedTaylorModel<X, R, N>,
    ) -> Result<TypedTaylorModel<X, <Y as Add<R>>::Output, N>, EnclosureError>
    where
        R: EnclosureValue<Scalar = X::Scalar>,
        Y: Add<R>,
        <Y as Add<R>>::Output: EnclosureValue<Scalar = X::Scalar>,
    {
        let MergedDomain::Compatible(domain) = merge_domains(self.domain, rhs.domain) else {
            return Err(EnclosureError::OutsideDomain);
        };

        Ok(TypedTaylorModel::from_raw(self.inner + rhs.inner, domain))
    }

    /// Strict subtraction that requires compatible domains instead of falling
    /// back to an interval enclosure on domain mismatch.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if both operands have active
    /// domains that differ.
    pub fn try_sub<R>(
        self,
        rhs: TypedTaylorModel<X, R, N>,
    ) -> Result<TypedTaylorModel<X, <Y as Sub<R>>::Output, N>, EnclosureError>
    where
        R: EnclosureValue<Scalar = X::Scalar>,
        Y: Sub<R>,
        <Y as Sub<R>>::Output: EnclosureValue<Scalar = X::Scalar>,
    {
        let MergedDomain::Compatible(domain) = merge_domains(self.domain, rhs.domain) else {
            return Err(EnclosureError::OutsideDomain);
        };

        Ok(TypedTaylorModel::from_raw(self.inner - rhs.inner, domain))
    }

    /// Strict multiplication that requires compatible domains instead of
    /// falling back to an interval enclosure on domain mismatch.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if both operands have active
    /// domains that differ.
    pub fn try_mul<R>(
        self,
        rhs: TypedTaylorModel<X, R, N>,
    ) -> Result<TypedTaylorModel<X, <Y as Mul<R>>::Output, N>, EnclosureError>
    where
        R: EnclosureValue<Scalar = X::Scalar>,
        Y: Mul<R>,
        <Y as Mul<R>>::Output: EnclosureValue<Scalar = X::Scalar>,
    {
        let MergedDomain::Compatible(domain) = merge_domains(self.domain, rhs.domain) else {
            return Err(EnclosureError::OutsideDomain);
        };

        Ok(TypedTaylorModel::from_raw(self.inner * rhs.inner, domain))
    }

    /// Certified square `self * self`, preserving the registered squared physical kind.
    #[inline]
    pub fn square(self) -> TypedTaylorModel<X, <Y as Mul<Y>>::Output, N>
    where
        Y: Mul<Y>,
        <Y as Mul<Y>>::Output: EnclosureValue<Scalar = X::Scalar>,
    {
        TypedTaylorModel::from_raw(self.inner.square(), self.domain)
    }

    /// Certified scaling by a typed interval factor `Enclosure<R>`.
    #[inline]
    pub fn scale<R>(self, factor: Enclosure<R>) -> TypedTaylorModel<X, <Y as Mul<R>>::Output, N>
    where
        R: EnclosureValue<Scalar = X::Scalar>,
        Y: Mul<R>,
        <Y as Mul<R>>::Output: EnclosureValue<Scalar = X::Scalar>,
    {
        TypedTaylorModel::from_raw(self.inner.scale_interval(factor.into_inner()), self.domain)
    }

    /// Certified reciprocal `1 / self`, preserving registered reciprocal kinds
    /// (for example `Resistance` -> `ElectricalConductance`).
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `self` is empty or
    /// [`EnclosureError::DivisionByZero`] if `self.enclosure()` contains zero
    /// or is unbounded.
    #[allow(clippy::type_complexity)]
    pub fn recip(
        self,
    ) -> Result<TypedTaylorModel<X, <<Y as Div<Y>>::Output as Div<Y>>::Output, N>, EnclosureError>
    where
        Y: Div<Y>,
        <Y as Div<Y>>::Output: thaum::One + Div<Y>,
        <<Y as Div<Y>>::Output as Div<Y>>::Output: EnclosureValue<Scalar = X::Scalar>,
    {
        Ok(TypedTaylorModel::from_raw(self.inner.recip()?, self.domain))
    }

    /// Certified typed division `self / rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if both operands carry
    /// distinct active domains, [`EnclosureError::Empty`] if `rhs` is empty, or
    /// [`EnclosureError::DivisionByZero`] if `rhs.enclosure()` contains zero or
    /// is unbounded.
    pub fn checked_div<R>(
        self,
        rhs: TypedTaylorModel<X, R, N>,
    ) -> Result<TypedTaylorModel<X, <Y as Div<R>>::Output, N>, EnclosureError>
    where
        R: EnclosureValue<Scalar = X::Scalar>,
        Y: Div<R>,
        <Y as Div<R>>::Output: EnclosureValue<Scalar = X::Scalar>,
    {
        let MergedDomain::Compatible(domain) = merge_domains(self.domain, rhs.domain) else {
            return Err(EnclosureError::OutsideDomain);
        };

        Ok(TypedTaylorModel::from_raw(
            self.inner.checked_div(rhs.inner)?,
            domain,
        ))
    }

    /// Certified square root $\sqrt{M(x)}$, preserving registered root kinds
    /// (for example `Area` -> `Length`).
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `self` is empty or
    /// [`EnclosureError::OutsideDomain`] if `self.enclosure()` is not strictly
    /// positive and bounded.
    pub fn sqrt(self) -> Result<TypedTaylorModel<X, Y::Root, N>, EnclosureError>
    where
        Y: EnclosureRoot,
        Y::Root: EnclosureValue<Scalar = X::Scalar>,
    {
        Ok(TypedTaylorModel::from_raw(self.inner.sqrt()?, self.domain))
    }

    /// Certified centered antiderivative $\int_m^x M(u)\,du$ anchored at the
    /// midpoint $m$ of `self.domain()`, producing physical kind `X * Y` (for
    /// example integrating `Velocity` over `Time` yields `Length`).
    ///
    /// To anchor the antiderivative at another point $x_0 \in D$, subtract
    /// `TypedTaylorModel::from_enclosure(antideriv.eval_at(x_0)?)`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if `self.domain()` is `None`
    /// (domain-independent constant; use [`Self::constant_on`] to bind a
    /// domain) or if the domain is unbounded / overflows, or
    /// [`EnclosureError::Empty`] if the domain is empty.
    pub fn integrate(self) -> Result<TypedTaylorModel<X, <X as Mul<Y>>::Output, N>, EnclosureError>
    where
        X: Mul<Y>,
        <X as Mul<Y>>::Output: EnclosureValue<Scalar = X::Scalar>,
    {
        let domain = self.domain.ok_or(EnclosureError::OutsideDomain)?;
        let (_, _, radius) = domain_center_and_radius(domain.into_inner())?;
        let integrated = self.inner.integrate(radius)?;

        Ok(TypedTaylorModel::from_raw(integrated, Some(domain)))
    }
}

impl<X, Y, const N: usize> TypedTaylorModel<X, Y, N>
where
    X: EnclosureValue,
    Y: DimensionlessEnclosure<Scalar = X::Scalar>,
{
    /// Certified non-negative integer power `self^exp`.
    #[inline]
    pub fn powi(self, exp: u32) -> Self {
        Self::from_raw(self.inner.powi(exp), self.domain)
    }

    /// Certified exponential $\exp(M(x))$.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `self` is empty.
    pub fn exp(self) -> Result<Self, EnclosureError> {
        Ok(Self::from_raw(self.inner.exp()?, self.domain))
    }

    /// Certified natural logarithm $\ln(M(x))$.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `self` is empty or
    /// [`EnclosureError::OutsideDomain`] if `self.enclosure()` is not strictly
    /// positive and bounded.
    pub fn ln(self) -> Result<Self, EnclosureError> {
        Ok(Self::from_raw(self.inner.ln()?, self.domain))
    }
}

impl<X, Y, const N: usize> TypedTaylorModel<X, Y, N>
where
    X: EnclosureValue,
    Y: TrigEnclosure<Scalar = X::Scalar>,
{
    /// Certified sine $\sin(M(x))$ for dimensionless values and typed angles.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `self` is empty.
    pub fn sin(self) -> Result<TypedTaylorModel<X, Y::Output, N>, EnclosureError> {
        Ok(TypedTaylorModel::from_raw(self.inner.sin()?, self.domain))
    }

    /// Certified cosine $\cos(M(x))$ for dimensionless values and typed angles.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `self` is empty.
    pub fn cos(self) -> Result<TypedTaylorModel<X, Y::Output, N>, EnclosureError> {
        Ok(TypedTaylorModel::from_raw(self.inner.cos()?, self.domain))
    }
}

impl<X, Y, R, const N: usize> Add<TypedTaylorModel<X, R, N>> for TypedTaylorModel<X, Y, N>
where
    X: EnclosureValue,
    Y: EnclosureValue<Scalar = X::Scalar> + Add<R>,
    R: EnclosureValue<Scalar = X::Scalar>,
    <Y as Add<R>>::Output: EnclosureValue<Scalar = X::Scalar>,
{
    type Output = TypedTaylorModel<X, <Y as Add<R>>::Output, N>;

    fn add(self, rhs: TypedTaylorModel<X, R, N>) -> Self::Output {
        match merge_domains(self.domain, rhs.domain) {
            MergedDomain::Compatible(domain) => {
                TypedTaylorModel::from_raw(self.inner + rhs.inner, domain)
            }
            MergedDomain::Mismatch => TypedTaylorModel::from_raw(
                RawTaylorModel::from_interval(self.inner.enclosure() + rhs.inner.enclosure()),
                None,
            ),
        }
    }
}

impl<X, Y, R, const N: usize> Sub<TypedTaylorModel<X, R, N>> for TypedTaylorModel<X, Y, N>
where
    X: EnclosureValue,
    Y: EnclosureValue<Scalar = X::Scalar> + Sub<R>,
    R: EnclosureValue<Scalar = X::Scalar>,
    <Y as Sub<R>>::Output: EnclosureValue<Scalar = X::Scalar>,
{
    type Output = TypedTaylorModel<X, <Y as Sub<R>>::Output, N>;

    fn sub(self, rhs: TypedTaylorModel<X, R, N>) -> Self::Output {
        match merge_domains(self.domain, rhs.domain) {
            MergedDomain::Compatible(domain) => {
                TypedTaylorModel::from_raw(self.inner - rhs.inner, domain)
            }
            MergedDomain::Mismatch => TypedTaylorModel::from_raw(
                RawTaylorModel::from_interval(self.inner.enclosure() - rhs.inner.enclosure()),
                None,
            ),
        }
    }
}

impl<X, Y, R, const N: usize> Mul<TypedTaylorModel<X, R, N>> for TypedTaylorModel<X, Y, N>
where
    X: EnclosureValue,
    Y: EnclosureValue<Scalar = X::Scalar> + Mul<R>,
    R: EnclosureValue<Scalar = X::Scalar>,
    <Y as Mul<R>>::Output: EnclosureValue<Scalar = X::Scalar>,
{
    type Output = TypedTaylorModel<X, <Y as Mul<R>>::Output, N>;

    fn mul(self, rhs: TypedTaylorModel<X, R, N>) -> Self::Output {
        match merge_domains(self.domain, rhs.domain) {
            MergedDomain::Compatible(domain) => {
                TypedTaylorModel::from_raw(self.inner * rhs.inner, domain)
            }
            MergedDomain::Mismatch => TypedTaylorModel::from_raw(
                RawTaylorModel::from_interval(self.inner.enclosure() * rhs.inner.enclosure()),
                None,
            ),
        }
    }
}

impl<X, Y, const N: usize> Neg for TypedTaylorModel<X, Y, N>
where
    X: EnclosureValue,
    Y: EnclosureValue<Scalar = X::Scalar> + Neg,
    <Y as Neg>::Output: EnclosureValue<Scalar = X::Scalar>,
{
    type Output = TypedTaylorModel<X, <Y as Neg>::Output, N>;

    fn neg(self) -> Self::Output {
        TypedTaylorModel::from_raw(-self.inner, self.domain)
    }
}

// ── Multivariate 2nd-Order Certified Core ────────────────────────────────────

/// Exact 1D enclosure of $l_i t_i + q_{ii} t_i^2$ over an arbitrary interval $t_i$,
/// combining endpoint + interior stationary point evaluation with direct interval
/// arithmetic.
fn eval_diag_quadratic<F: EnclosureScalar>(
    li: Interval<F>,
    qii: Interval<F>,
    ti: Interval<F>,
) -> Interval<F> {
    if qii == Interval::ZERO {
        return li * ti;
    }

    if li == Interval::ZERO {
        return qii * ti.square();
    }

    let direct = li * ti + qii * ti.square();

    let Some((lo, hi)) = ti.bounds() else {
        return Interval::empty();
    };

    let (Ok(lo_iv), Ok(hi_iv)) = (Interval::point(lo), Interval::point(hi)) else {
        return direct;
    };

    let g_lo = lo_iv * (li + qii * lo_iv);
    let g_hi = hi_iv * (li + qii * hi_iv);
    let mut exact = g_lo.hull(g_hi);

    if !qii.contains_zero() {
        let two_q = int_interval::<F>(2) * qii;

        if let Ok(t_star) = (-li).checked_div(two_q) {
            if t_star.overlaps(ti) {
                let four_q = int_interval::<F>(4) * qii;

                if let Ok(vertex) = (-(li.square())).checked_div(four_q) {
                    exact = exact.hull(vertex);
                } else {
                    return direct;
                }
            }
        } else {
            return direct;
        }
    }

    exact.intersection(direct)
}

#[derive(Clone, Copy)]
struct MultiCore<F: EnclosureScalar, const V: usize> {
    c0: F,
    linear: [F; V],
    quad: [[F; V]; V],
    remainder: Interval<F>,
}

impl<F: EnclosureScalar, const V: usize> PartialEq for MultiCore<F, V> {
    fn eq(&self, other: &Self) -> bool {
        scalar_eq(self.c0, other.c0)
            && self.remainder == other.remainder
            && self
                .linear
                .iter()
                .zip(other.linear.iter())
                .all(|(&a, &b)| scalar_eq(a, b))
            && self
                .quad
                .iter()
                .zip(other.quad.iter())
                .all(|(r1, r2)| r1.iter().zip(r2.iter()).all(|(&a, &b)| scalar_eq(a, b)))
    }
}

impl<F: EnclosureScalar, const V: usize> MultiCore<F, V> {
    fn empty() -> Self {
        Self {
            c0: zero_scalar(),
            linear: [zero_scalar(); V],
            quad: [[zero_scalar(); V]; V],
            remainder: Interval::empty(),
        }
    }

    fn from_interval(value: Interval<F>) -> Self {
        let (mid, delta) = split_coeff(value);

        Self {
            c0: mid,
            linear: [zero_scalar(); V],
            quad: [[zero_scalar(); V]; V],
            remainder: delta,
        }
    }

    fn constant(value: F) -> Result<Self, EnclosureError> {
        let pt = Interval::point(value)?;

        Ok(Self::from_interval(pt))
    }

    fn variable(index: usize, domain: Interval<F>) -> Result<Self, EnclosureError> {
        if index >= V {
            return Err(EnclosureError::OutsideDomain);
        }

        let (mid_iv, _, radius) = domain_center_and_radius(domain)?;
        let mid = mid_iv.lower().ok_or(EnclosureError::OutsideDomain)?;

        let mut linear = [zero_scalar(); V];
        linear[index] = radius;

        Ok(Self {
            c0: mid,
            linear,
            quad: [[zero_scalar(); V]; V],
            remainder: Interval::ZERO,
        })
    }

    fn poly_enclosure(&self) -> Interval<F> {
        let unit = unit_interval::<F>();

        self.eval_poly_on_box(&[unit; V])
    }

    #[inline]
    fn enclosure(&self) -> Interval<F> {
        self.poly_enclosure() + self.remainder
    }

    /// Fold a sorted list of pinned (point-interval) axes into `(c0_iv, lin_iv)`,
    /// eliminating all cross-terms involving those axes.
    fn fold_pinned_axes(
        &self,
        pinned: &[usize],
        rem_active: &[usize],
        pin_val: &[Interval<F>; V],
        mut c0_iv: Interval<F>,
        mut lin_iv: [Interval<F>; V],
    ) -> (Interval<F>, [Interval<F>; V]) {
        for (ip, &p) in pinned.iter().enumerate() {
            let tp = pin_val[p];
            let mut inner = lin_iv[p];

            if !is_zero_scalar(self.quad[p][p]) {
                inner += point_or_entire(self.quad[p][p]) * tp;
            }

            for &p2 in &pinned[(ip + 1)..] {
                if !is_zero_scalar(self.quad[p][p2]) {
                    inner += point_or_entire(self.quad[p][p2]) * pin_val[p2];
                }
            }

            if inner != Interval::ZERO {
                c0_iv += tp * inner;
            }

            for &r in rem_active {
                let (lo_idx, hi_idx) = if p < r { (p, r) } else { (r, p) };

                if !is_zero_scalar(self.quad[lo_idx][hi_idx]) {
                    lin_iv[r] += point_or_entire(self.quad[lo_idx][hi_idx]) * tp;
                }
            }
        }

        (c0_iv, lin_iv)
    }

    /// Compute rigorous directed-rounding interval enclosures of
    /// `dp/dt_i = lin_iv[i] + 2 * q_ii * t_i + sum_{j != i, j in active} q_ij * t_j`
    /// for all `i` in `active`.
    fn partial_derivative_bounds(
        &self,
        active: &[usize],
        lin_iv: &[Interval<F>; V],
        t: &[Interval<F>; V],
    ) -> [Interval<F>; V] {
        let two = int_interval::<F>(2);
        let mut dp = [Interval::<F>::ZERO; V];

        for &i in active {
            let mut acc = lin_iv[i];

            if !is_zero_scalar(self.quad[i][i]) {
                acc += (two * point_or_entire(self.quad[i][i])) * t[i];
            }

            dp[i] = acc;
        }

        for (ia, &i) in active.iter().enumerate() {
            for &j in &active[(ia + 1)..] {
                if !is_zero_scalar(self.quad[i][j]) {
                    let qij = point_or_entire(self.quad[i][j]);
                    dp[i] += qij * t[j];
                    dp[j] += qij * t[i];
                }
            }
        }

        dp
    }

    /// Enclose the reduced quadratic over `active` using exact 1D diagonal bounds
    /// intersected with bilinear factorization (without monotonicity reduction).
    fn eval_active_poly_basic(
        &self,
        active: &[usize],
        c0_iv: Interval<F>,
        lin_iv: &[Interval<F>; V],
        t: &[Interval<F>; V],
    ) -> Interval<F> {
        if active.is_empty() {
            return c0_iv;
        }

        // Form 1: exact 1D diagonal quadratic bounds + direct off-diagonal products.
        let mut diag_form = c0_iv;

        for (ia, &i) in active.iter().enumerate() {
            let ti = t[i];
            let li = lin_iv[i];
            let qii = if is_zero_scalar(self.quad[i][i]) {
                Interval::ZERO
            } else {
                point_or_entire(self.quad[i][i])
            };

            if li != Interval::ZERO || qii != Interval::ZERO {
                diag_form += eval_diag_quadratic(li, qii, ti);
            }

            for &j in &active[(ia + 1)..] {
                if !is_zero_scalar(self.quad[i][j]) {
                    diag_form += point_or_entire(self.quad[i][j]) * ti * t[j];
                }
            }
        }

        // Form 2: bilinearly factored evaluation c0 + sum_i t_i * (l_i + q_ii * t_i + sum_{j>i} q_ij * t_j).
        let mut factored = c0_iv;

        for (ia, &i) in active.iter().enumerate() {
            let ti = t[i];
            let mut inner = lin_iv[i];

            if !is_zero_scalar(self.quad[i][i]) {
                inner += point_or_entire(self.quad[i][i]) * ti;
            }

            for &j in &active[(ia + 1)..] {
                if !is_zero_scalar(self.quad[i][j]) {
                    inner += point_or_entire(self.quad[i][j]) * t[j];
                }
            }

            if inner != Interval::ZERO {
                factored += ti * inner;
            }
        }

        diag_form.intersection(factored)
    }

    /// Enclose the reduced quadratic over `active`, applying up to `mono_depth`
    /// passes of certified `O(V^2)` partial-derivative monotonicity reduction
    /// intersected with the basic enclosure forms.
    fn eval_active_poly(
        &self,
        active: &[usize],
        c0_iv: Interval<F>,
        lin_iv: &[Interval<F>; V],
        t: &[Interval<F>; V],
        mono_depth: u8,
    ) -> Interval<F> {
        let base = self.eval_active_poly_basic(active, c0_iv, lin_iv, t);

        if mono_depth == 0 || active.is_empty() {
            return base;
        }

        let dp = self.partial_derivative_bounds(active, lin_iv, t);

        let mut pinned = [0usize; V];
        let mut p_len = 0usize;
        let mut rem_active = [0usize; V];
        let mut r_len = 0usize;
        let mut min_pin = [Interval::<F>::ZERO; V];
        let mut max_pin = [Interval::<F>::ZERO; V];

        for &i in active {
            if let Some((dp_lo, dp_hi)) = dp[i].endpoints()
                && let Some((lo, hi)) = t[i].bounds()
                && let (Ok(lo_pt), Ok(hi_pt)) = (Interval::point(lo), Interval::point(hi))
            {
                if dp_lo >= Endpoint::ZERO {
                    pinned[p_len] = i;
                    p_len += 1;
                    min_pin[i] = lo_pt;
                    max_pin[i] = hi_pt;
                    continue;
                }

                if dp_hi <= Endpoint::ZERO {
                    pinned[p_len] = i;
                    p_len += 1;
                    min_pin[i] = hi_pt;
                    max_pin[i] = lo_pt;
                    continue;
                }
            }

            rem_active[r_len] = i;
            r_len += 1;
        }

        if p_len == 0 {
            return base;
        }

        let (min_c0, min_lin) = self.fold_pinned_axes(
            &pinned[..p_len],
            &rem_active[..r_len],
            &min_pin,
            c0_iv,
            *lin_iv,
        );
        let min_enc =
            self.eval_active_poly(&rem_active[..r_len], min_c0, &min_lin, t, mono_depth - 1);

        let (max_c0, max_lin) = self.fold_pinned_axes(
            &pinned[..p_len],
            &rem_active[..r_len],
            &max_pin,
            c0_iv,
            *lin_iv,
        );
        let max_enc =
            self.eval_active_poly(&rem_active[..r_len], max_c0, &max_lin, t, mono_depth - 1);

        if let (Some((lo_ep, _)), Some((_, hi_ep))) = (min_enc.endpoints(), max_enc.endpoints())
            && let Ok(mono_enc) = Interval::from_endpoints(Some((lo_ep, hi_ep)))
        {
            base.intersection(mono_enc)
        } else {
            base
        }
    }

    fn eval_poly_on_box(&self, t: &[Interval<F>; V]) -> Interval<F> {
        if t.iter().any(|ti| ti.is_empty()) {
            return Interval::empty();
        }

        let c0_iv = if is_zero_scalar(self.c0) {
            Interval::ZERO
        } else {
            point_or_entire(self.c0)
        };

        let mut lin_iv = [Interval::<F>::ZERO; V];
        let mut point_axes = [0usize; V];
        let mut p_len = 0usize;
        let mut wide_axes = [0usize; V];
        let mut w_len = 0usize;

        for (i, &ti) in t.iter().enumerate() {
            if !is_zero_scalar(self.linear[i]) {
                lin_iv[i] = point_or_entire(self.linear[i]);
            }

            if is_point_interval(ti) {
                point_axes[p_len] = i;
                p_len += 1;
            } else {
                wide_axes[w_len] = i;
                w_len += 1;
            }
        }

        // Fast single-pass factored evaluation when every axis is a point interval.
        if w_len == 0 {
            let (folded_c0, _) = self.fold_pinned_axes(&point_axes[..p_len], &[], t, c0_iv, lin_iv);
            return folded_c0;
        }

        let (eff_c0, eff_lin) = if p_len > 0 {
            self.fold_pinned_axes(&point_axes[..p_len], &wide_axes[..w_len], t, c0_iv, lin_iv)
        } else {
            (c0_iv, lin_iv)
        };

        self.eval_active_poly(&wide_axes[..w_len], eff_c0, &eff_lin, t, 2)
    }

    fn eval_normalized(&self, t: &[Interval<F>; V]) -> Interval<F> {
        if self.remainder.is_empty() || t.iter().any(|ti| ti.is_empty()) {
            return Interval::empty();
        }

        self.eval_poly_on_box(t) + self.remainder
    }

    fn enclosure_subdivided(&self, subdivisions_per_axis: usize) -> Interval<F> {
        const MAX_CELLS: usize = 4096;
        const MAX_PRECOMP_K: usize = 64;

        let base = self.enclosure();

        if subdivisions_per_axis <= 1 || V == 0 || self.remainder.is_empty() {
            return base;
        }

        let unit = unit_interval::<F>();
        let unit_box = [unit; V];
        let c0_iv = if is_zero_scalar(self.c0) {
            Interval::ZERO
        } else {
            point_or_entire(self.c0)
        };

        let mut lin_iv = [Interval::<F>::ZERO; V];
        let mut all_axes = [0usize; V];

        for i in 0..V {
            all_axes[i] = i;

            if !is_zero_scalar(self.linear[i]) {
                lin_iv[i] = point_or_entire(self.linear[i]);
            }
        }

        // Pin certified monotone axes to their exact endpoints and only subdivide
        // non-monotone axes.
        let dp = self.partial_derivative_bounds(&all_axes, &lin_iv, &unit_box);
        let neg_one = -Interval::ONE;
        let pos_one = Interval::ONE;

        let mut mono_axes = [0usize; V];
        let mut m_len = 0usize;
        let mut non_mono_axes = [0usize; V];
        let mut nm_len = 0usize;
        let mut min_pin = [Interval::<F>::ZERO; V];
        let mut max_pin = [Interval::<F>::ZERO; V];

        for i in 0..V {
            if let Some((dp_lo, dp_hi)) = dp[i].endpoints() {
                if dp_lo >= Endpoint::ZERO {
                    mono_axes[m_len] = i;
                    m_len += 1;
                    min_pin[i] = neg_one;
                    max_pin[i] = pos_one;
                    continue;
                }

                if dp_hi <= Endpoint::ZERO {
                    mono_axes[m_len] = i;
                    m_len += 1;
                    min_pin[i] = pos_one;
                    max_pin[i] = neg_one;
                    continue;
                }
            }

            non_mono_axes[nm_len] = i;
            nm_len += 1;
        }

        if nm_len == 0 {
            return base;
        }

        let Ok(nm_u32) = u32::try_from(nm_len) else {
            return base;
        };

        let Some(total_cells) = subdivisions_per_axis.checked_pow(nm_u32) else {
            return base;
        };

        if total_cells > MAX_CELLS {
            return base;
        }

        let (min_c0, min_lin, max_c0, max_lin) = if m_len > 0 {
            let (mc0, mlin) = self.fold_pinned_axes(
                &mono_axes[..m_len],
                &non_mono_axes[..nm_len],
                &min_pin,
                c0_iv,
                lin_iv,
            );
            let (xc0, xlin) = self.fold_pinned_axes(
                &mono_axes[..m_len],
                &non_mono_axes[..nm_len],
                &max_pin,
                c0_iv,
                lin_iv,
            );
            (mc0, mlin, xc0, xlin)
        } else {
            (c0_iv, lin_iv, c0_iv, lin_iv)
        };

        let k = subdivisions_per_axis;
        let k_iv = int_interval::<F>(k);
        let two = int_interval::<F>(2);
        let mut t_box = unit_box;
        let mut min_hull = Interval::empty();
        let mut max_hull = Interval::empty();

        if nm_len == 1 {
            let axis = non_mono_axes[0];
            let mut prev_edge = neg_one;

            for idx in 0..k {
                let next_edge = if idx + 1 == k {
                    pos_one
                } else {
                    (two * int_interval::<F>(idx + 1))
                        .checked_div(k_iv)
                        .unwrap_or_else(|_| Interval::entire())
                        - pos_one
                };

                t_box[axis] = prev_edge.hull(next_edge).intersection(unit);
                prev_edge = next_edge;

                if m_len == 0 {
                    min_hull = min_hull.hull(self.eval_active_poly(
                        &non_mono_axes[..1],
                        min_c0,
                        &min_lin,
                        &t_box,
                        1,
                    ));
                } else {
                    min_hull = min_hull.hull(self.eval_active_poly(
                        &non_mono_axes[..1],
                        min_c0,
                        &min_lin,
                        &t_box,
                        1,
                    ));
                    max_hull = max_hull.hull(self.eval_active_poly(
                        &non_mono_axes[..1],
                        max_c0,
                        &max_lin,
                        &t_box,
                        1,
                    ));
                }
            }
        } else {
            // Since k^nm_len <= 4096 and nm_len >= 2, k <= 64 always holds.
            debug_assert!(k <= MAX_PRECOMP_K);

            let mut sub_ivs = [unit; MAX_PRECOMP_K];
            let mut prev_edge = neg_one;

            for (idx, slot) in sub_ivs.iter_mut().take(k).enumerate() {
                let next_edge = if idx + 1 == k {
                    pos_one
                } else {
                    (two * int_interval::<F>(idx + 1))
                        .checked_div(k_iv)
                        .unwrap_or_else(|_| Interval::entire())
                        - pos_one
                };

                *slot = prev_edge.hull(next_edge).intersection(unit);
                prev_edge = next_edge;
            }

            let mut digits = [0usize; V];

            for &axis in &non_mono_axes[..nm_len] {
                t_box[axis] = sub_ivs[0];
            }

            for _ in 0..total_cells {
                if m_len == 0 {
                    min_hull = min_hull.hull(self.eval_active_poly(
                        &non_mono_axes[..nm_len],
                        min_c0,
                        &min_lin,
                        &t_box,
                        1,
                    ));
                } else {
                    min_hull = min_hull.hull(self.eval_active_poly(
                        &non_mono_axes[..nm_len],
                        min_c0,
                        &min_lin,
                        &t_box,
                        1,
                    ));
                    max_hull = max_hull.hull(self.eval_active_poly(
                        &non_mono_axes[..nm_len],
                        max_c0,
                        &max_lin,
                        &t_box,
                        1,
                    ));
                }

                for d in 0..nm_len {
                    digits[d] += 1;

                    if digits[d] < k {
                        t_box[non_mono_axes[d]] = sub_ivs[digits[d]];
                        break;
                    }

                    digits[d] = 0;
                    t_box[non_mono_axes[d]] = sub_ivs[0];
                }
            }
        }

        let poly_hull = if m_len == 0 {
            min_hull
        } else if let (Some((lo_ep, _)), Some((_, hi_ep))) =
            (min_hull.endpoints(), max_hull.endpoints())
            && let Ok(combined) = Interval::from_endpoints(Some((lo_ep, hi_ep)))
        {
            combined
        } else {
            min_hull.hull(max_hull)
        };

        (poly_hull + self.remainder).intersection(base)
    }

    fn neg(self) -> Self {
        let mut linear = [zero_scalar(); V];
        let mut quad = [[zero_scalar(); V]; V];

        for (i, slot) in linear.iter_mut().enumerate() {
            if !is_zero_scalar(self.linear[i]) {
                *slot = neg_scalar(self.linear[i]);
            }
        }

        for (i, row) in quad.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate().skip(i) {
                if !is_zero_scalar(self.quad[i][j]) {
                    *slot = neg_scalar(self.quad[i][j]);
                }
            }
        }

        Self {
            c0: neg_scalar(self.c0),
            linear,
            quad,
            remainder: -self.remainder,
        }
    }

    fn add(self, rhs: Self) -> Self {
        if self.remainder.is_empty() || rhs.remainder.is_empty() {
            return Self::empty();
        }

        let unit = unit_interval::<F>();
        let sq = unit_square_interval::<F>();

        let (c0, d0) = split_coeff(point_or_entire(self.c0) + point_or_entire(rhs.c0));
        let mut rem = self.remainder + rhs.remainder + d0;
        let mut linear = [zero_scalar(); V];
        let mut quad = [[zero_scalar(); V]; V];

        for (i, slot) in linear.iter_mut().enumerate() {
            let az = is_zero_scalar(self.linear[i]);
            let bz = is_zero_scalar(rhs.linear[i]);

            if az && bz {
                continue;
            }

            if az {
                *slot = rhs.linear[i];
                continue;
            }

            if bz {
                *slot = self.linear[i];
                continue;
            }

            let sum = point_or_entire(self.linear[i]) + point_or_entire(rhs.linear[i]);
            let (mid, delta) = split_coeff(sum);
            *slot = mid;
            rem += delta * unit;
        }

        for (i, row) in quad.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate().skip(i) {
                let az = is_zero_scalar(self.quad[i][j]);
                let bz = is_zero_scalar(rhs.quad[i][j]);

                if az && bz {
                    continue;
                }

                if az {
                    *slot = rhs.quad[i][j];
                    continue;
                }

                if bz {
                    *slot = self.quad[i][j];
                    continue;
                }

                let sum = point_or_entire(self.quad[i][j]) + point_or_entire(rhs.quad[i][j]);
                let (mid, delta) = split_coeff(sum);
                *slot = mid;
                rem += delta * if i == j { sq } else { unit };
            }
        }

        Self {
            c0,
            linear,
            quad,
            remainder: rem,
        }
    }

    fn sub(self, rhs: Self) -> Self {
        if self.remainder.is_empty() || rhs.remainder.is_empty() {
            return Self::empty();
        }

        let unit = unit_interval::<F>();
        let sq = unit_square_interval::<F>();

        let (c0, d0) = split_coeff(point_or_entire(self.c0) - point_or_entire(rhs.c0));
        let mut rem = self.remainder - rhs.remainder + d0;
        let mut linear = [zero_scalar(); V];
        let mut quad = [[zero_scalar(); V]; V];

        for (i, slot) in linear.iter_mut().enumerate() {
            let az = is_zero_scalar(self.linear[i]);
            let bz = is_zero_scalar(rhs.linear[i]);

            if az && bz {
                continue;
            }

            if bz {
                *slot = self.linear[i];
                continue;
            }

            if az {
                *slot = neg_scalar(rhs.linear[i]);
                continue;
            }

            let diff = point_or_entire(self.linear[i]) - point_or_entire(rhs.linear[i]);
            let (mid, delta) = split_coeff(diff);
            *slot = mid;
            rem += delta * unit;
        }

        for (i, row) in quad.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate().skip(i) {
                let az = is_zero_scalar(self.quad[i][j]);
                let bz = is_zero_scalar(rhs.quad[i][j]);

                if az && bz {
                    continue;
                }

                if bz {
                    *slot = self.quad[i][j];
                    continue;
                }

                if az {
                    *slot = neg_scalar(rhs.quad[i][j]);
                    continue;
                }

                let diff = point_or_entire(self.quad[i][j]) - point_or_entire(rhs.quad[i][j]);
                let (mid, delta) = split_coeff(diff);
                *slot = mid;
                rem += delta * if i == j { sq } else { unit };
            }
        }

        Self {
            c0,
            linear,
            quad,
            remainder: rem,
        }
    }

    fn scale_interval(self, factor: Interval<F>) -> Self {
        if self.remainder.is_empty() || factor.is_empty() {
            return Self::empty();
        }

        let unit = unit_interval::<F>();
        let sq = unit_square_interval::<F>();

        let (c0, d0) = split_coeff(point_or_entire(self.c0) * factor);
        let mut rem = self.remainder * factor + d0;
        let mut linear = [zero_scalar(); V];
        let mut quad = [[zero_scalar(); V]; V];

        for (i, slot) in linear.iter_mut().enumerate() {
            if is_zero_scalar(self.linear[i]) {
                continue;
            }

            let prod = point_or_entire(self.linear[i]) * factor;
            let (mid, delta) = split_coeff(prod);
            *slot = mid;
            rem += delta * unit;
        }

        for (i, row) in quad.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate().skip(i) {
                if is_zero_scalar(self.quad[i][j]) {
                    continue;
                }

                let prod = point_or_entire(self.quad[i][j]) * factor;
                let (mid, delta) = split_coeff(prod);
                *slot = mid;
                rem += delta * if i == j { sq } else { unit };
            }
        }

        Self {
            c0,
            linear,
            quad,
            remainder: rem,
        }
    }

    fn mul(self, rhs: Self) -> Self {
        if self.remainder.is_empty() || rhs.remainder.is_empty() {
            return Self::empty();
        }

        let unit = unit_interval::<F>();
        let sq = unit_square_interval::<F>();

        let a0_nz = !is_zero_scalar(self.c0);
        let b0_nz = !is_zero_scalar(rhs.c0);
        let a0 = if a0_nz {
            point_or_entire(self.c0)
        } else {
            Interval::ZERO
        };
        let b0 = if b0_nz {
            point_or_entire(rhs.c0)
        } else {
            Interval::ZERO
        };

        // O(V^2) sparsity scan into stack-resident flags/indices.
        let mut a_lin_nz = [false; V];
        let mut b_lin_nz = [false; V];
        let mut a_lin_iv = [Interval::<F>::ZERO; V];
        let mut b_lin_iv = [Interval::<F>::ZERO; V];
        let mut a_has_lin = false;
        let mut b_has_lin = false;
        let mut a_lin_max_p1 = 0usize;
        let mut b_lin_max_p1 = 0usize;

        for i in 0..V {
            if !is_zero_scalar(self.linear[i]) {
                a_lin_nz[i] = true;
                a_lin_iv[i] = point_or_entire(self.linear[i]);
                a_has_lin = true;
                a_lin_max_p1 = i + 1;
            }

            if !is_zero_scalar(rhs.linear[i]) {
                b_lin_nz[i] = true;
                b_lin_iv[i] = point_or_entire(rhs.linear[i]);
                b_has_lin = true;
                b_lin_max_p1 = i + 1;
            }
        }

        let mut a_quad_var_nz = [false; V];
        let mut b_quad_var_nz = [false; V];
        let mut a_quad_max_col = [0usize; V];
        let mut b_quad_max_col = [0usize; V];
        let mut a_has_quad = false;
        let mut b_has_quad = false;

        for i in 0..V {
            if !is_zero_scalar(self.quad[i][i]) {
                a_quad_var_nz[i] = true;
                a_has_quad = true;
            }

            if !is_zero_scalar(rhs.quad[i][i]) {
                b_quad_var_nz[i] = true;
                b_has_quad = true;
            }

            for j in (i + 1)..V {
                if !is_zero_scalar(self.quad[i][j]) {
                    a_quad_var_nz[i] = true;
                    a_quad_var_nz[j] = true;
                    a_quad_max_col[i] = j;
                    a_has_quad = true;
                }

                if !is_zero_scalar(rhs.quad[i][j]) {
                    b_quad_var_nz[i] = true;
                    b_quad_var_nz[j] = true;
                    b_quad_max_col[i] = j;
                    b_has_quad = true;
                }
            }
        }

        let a_q = |i: usize, j: usize| point_or_entire(self.quad[i][j]);
        let b_q = |i: usize, j: usize| point_or_entire(rhs.quad[i][j]);

        // Degree 0.
        let (c0, mut rem) = if a0_nz && b0_nz {
            split_coeff(a0 * b0)
        } else {
            (zero_scalar(), Interval::ZERO)
        };

        // Degree 1.
        let mut linear = [zero_scalar(); V];

        if (a0_nz && b_has_lin) || (b0_nz && a_has_lin) {
            for (i, slot) in linear.iter_mut().enumerate() {
                let t1 = a0_nz && b_lin_nz[i];
                let t2 = b0_nz && a_lin_nz[i];

                if !t1 && !t2 {
                    continue;
                }

                let mut sum = Interval::ZERO;

                if t1 {
                    sum += a0 * b_lin_iv[i];
                }

                if t2 {
                    sum += b0 * a_lin_iv[i];
                }

                let (mid, delta) = split_coeff(sum);
                *slot = mid;
                rem += delta * unit;
            }
        }

        // Degree 2 (upper triangle i <= j).
        let mut quad = [[zero_scalar(); V]; V];

        if (a0_nz && b_has_quad) || (b0_nz && a_has_quad) || (a_has_lin && b_has_lin) {
            for (i, quad_row) in quad.iter_mut().enumerate() {
                let d1 = a0_nz && !is_zero_scalar(rhs.quad[i][i]);
                let d2 = b0_nz && !is_zero_scalar(self.quad[i][i]);
                let d3 = a_lin_nz[i] && b_lin_nz[i];

                if d1 || d2 || d3 {
                    let mut diag_sum = Interval::ZERO;

                    if d1 {
                        diag_sum += a0 * b_q(i, i);
                    }

                    if d2 {
                        diag_sum += b0 * a_q(i, i);
                    }

                    if d3 {
                        diag_sum += a_lin_iv[i] * b_lin_iv[i];
                    }

                    let (mid, delta) = split_coeff(diag_sum);
                    quad_row[i] = mid;
                    rem += delta * sq;
                }

                let row_active = (a0_nz && b_quad_max_col[i] > i)
                    || (b0_nz && a_quad_max_col[i] > i)
                    || (a_lin_nz[i] && b_lin_max_p1 > i + 1)
                    || (b_lin_nz[i] && a_lin_max_p1 > i + 1);

                if !row_active {
                    continue;
                }

                for (j, slot) in quad_row.iter_mut().enumerate().skip(i + 1) {
                    let o1 = a0_nz && !is_zero_scalar(rhs.quad[i][j]);
                    let o2 = b0_nz && !is_zero_scalar(self.quad[i][j]);
                    let o3 = a_lin_nz[i] && b_lin_nz[j];
                    let o4 = a_lin_nz[j] && b_lin_nz[i];

                    if !(o1 || o2 || o3 || o4) {
                        continue;
                    }

                    let mut off_sum = Interval::ZERO;

                    if o1 {
                        off_sum += a0 * b_q(i, j);
                    }

                    if o2 {
                        off_sum += b0 * a_q(i, j);
                    }

                    if o3 {
                        off_sum += a_lin_iv[i] * b_lin_iv[j];
                    }

                    if o4 {
                        off_sum += a_lin_iv[j] * b_lin_iv[i];
                    }

                    let (mid, delta) = split_coeff(off_sum);
                    *slot = mid;
                    rem += delta * unit;
                }
            }
        }

        // Degree 3 cross-terms (L_A * Q_B + L_B * Q_A), grouped by distinct sorted
        // monomial triple (a <= b <= c) so cancelling terms cancel before sweeping
        // each distinct monomial independently into `rem`.
        // Bypassed completely when no linear-quadratic pair exists.
        if (a_has_lin && b_has_quad) || (b_has_lin && a_has_quad) {
            let mut deg3_vars = [0usize; V];
            let mut n3 = 0usize;
            let mut lin_vars = [0usize; V];
            let mut n_lin = 0usize;

            for k in 0..V {
                let lin_active = (b_has_quad && a_lin_nz[k]) || (a_has_quad && b_lin_nz[k]);

                if lin_active {
                    lin_vars[n_lin] = k;
                    n_lin += 1;
                }

                let quad_active =
                    (a_has_lin && b_quad_var_nz[k]) || (b_has_lin && a_quad_var_nz[k]);

                if lin_active || quad_active {
                    deg3_vars[n3] = k;
                    n3 += 1;
                }
            }

            for ia in 0..n3 {
                let a = deg3_vars[ia];
                let a_qaa_nz = !is_zero_scalar(self.quad[a][a]);
                let b_qaa_nz = !is_zero_scalar(rhs.quad[a][a]);

                if (a_lin_nz[a] && b_qaa_nz) || (b_lin_nz[a] && a_qaa_nz) {
                    let mut coeff_aaa = Interval::ZERO;

                    if a_lin_nz[a] && b_qaa_nz {
                        coeff_aaa += a_lin_iv[a] * b_q(a, a);
                    }

                    if b_lin_nz[a] && a_qaa_nz {
                        coeff_aaa += b_lin_iv[a] * a_q(a, a);
                    }

                    rem += coeff_aaa * unit;
                }

                for ib in (ia + 1)..n3 {
                    let b = deg3_vars[ib];
                    let a_qab_nz = !is_zero_scalar(self.quad[a][b]);
                    let b_qab_nz = !is_zero_scalar(rhs.quad[a][b]);
                    let a_qbb_nz = !is_zero_scalar(self.quad[b][b]);
                    let b_qbb_nz = !is_zero_scalar(rhs.quad[b][b]);

                    if (a_lin_nz[b] && b_qaa_nz)
                        || (b_lin_nz[b] && a_qaa_nz)
                        || (a_lin_nz[a] && b_qab_nz)
                        || (b_lin_nz[a] && a_qab_nz)
                    {
                        let mut coeff_aab = Interval::ZERO;

                        if a_lin_nz[b] && b_qaa_nz {
                            coeff_aab += a_lin_iv[b] * b_q(a, a);
                        }

                        if b_lin_nz[b] && a_qaa_nz {
                            coeff_aab += b_lin_iv[b] * a_q(a, a);
                        }

                        if a_lin_nz[a] && b_qab_nz {
                            coeff_aab += a_lin_iv[a] * b_q(a, b);
                        }

                        if b_lin_nz[a] && a_qab_nz {
                            coeff_aab += b_lin_iv[a] * a_q(a, b);
                        }

                        rem += coeff_aab * unit;
                    }

                    if (a_lin_nz[a] && b_qbb_nz)
                        || (b_lin_nz[a] && a_qbb_nz)
                        || (a_lin_nz[b] && b_qab_nz)
                        || (b_lin_nz[b] && a_qab_nz)
                    {
                        let mut coeff_abb = Interval::ZERO;

                        if a_lin_nz[a] && b_qbb_nz {
                            coeff_abb += a_lin_iv[a] * b_q(b, b);
                        }

                        if b_lin_nz[a] && a_qbb_nz {
                            coeff_abb += b_lin_iv[a] * a_q(b, b);
                        }

                        if a_lin_nz[b] && b_qab_nz {
                            coeff_abb += a_lin_iv[b] * b_q(a, b);
                        }

                        if b_lin_nz[b] && a_qab_nz {
                            coeff_abb += b_lin_iv[b] * a_q(a, b);
                        }

                        rem += coeff_abb * unit;
                    }

                    let has_a_bc = a_lin_nz[a] && b_quad_max_col[b] > b;
                    let has_b_bc = b_lin_nz[a] && a_quad_max_col[b] > b;
                    let has_a_ac = a_lin_nz[b] && b_quad_max_col[a] > b;
                    let has_b_ac = b_lin_nz[b] && a_quad_max_col[a] > b;
                    let has_c_ab =
                        (b_qab_nz && a_lin_max_p1 > b + 1) || (a_qab_nz && b_lin_max_p1 > b + 1);

                    if has_a_bc || has_b_bc || has_a_ac || has_b_ac {
                        for &c in &deg3_vars[(ib + 1)..n3] {
                            let t1 = has_a_bc && !is_zero_scalar(rhs.quad[b][c]);
                            let t2 = has_b_bc && !is_zero_scalar(self.quad[b][c]);
                            let t3 = has_a_ac && !is_zero_scalar(rhs.quad[a][c]);
                            let t4 = has_b_ac && !is_zero_scalar(self.quad[a][c]);
                            let t5 = b_qab_nz && a_lin_nz[c];
                            let t6 = a_qab_nz && b_lin_nz[c];

                            if !(t1 || t2 || t3 || t4 || t5 || t6) {
                                continue;
                            }

                            let mut coeff_abc = Interval::ZERO;

                            if t1 {
                                coeff_abc += a_lin_iv[a] * b_q(b, c);
                            }

                            if t2 {
                                coeff_abc += b_lin_iv[a] * a_q(b, c);
                            }

                            if t3 {
                                coeff_abc += a_lin_iv[b] * b_q(a, c);
                            }

                            if t4 {
                                coeff_abc += b_lin_iv[b] * a_q(a, c);
                            }

                            if t5 {
                                coeff_abc += a_lin_iv[c] * b_q(a, b);
                            }

                            if t6 {
                                coeff_abc += b_lin_iv[c] * a_q(a, b);
                            }

                            rem += coeff_abc * unit;
                        }
                    } else if has_c_ab {
                        for &c in &lin_vars[..n_lin] {
                            if c <= b {
                                continue;
                            }

                            let t5 = b_qab_nz && a_lin_nz[c];
                            let t6 = a_qab_nz && b_lin_nz[c];

                            if !t5 && !t6 {
                                continue;
                            }

                            let mut coeff_abc = Interval::ZERO;

                            if t5 {
                                coeff_abc += a_lin_iv[c] * b_q(a, b);
                            }

                            if t6 {
                                coeff_abc += b_lin_iv[c] * a_q(a, b);
                            }

                            rem += coeff_abc * unit;
                        }
                    }
                }
            }
        }

        // Degree 4 cross-terms (Q_A * Q_B), grouped by distinct sorted 4-tuple
        // (a <= b <= c <= d), sweeping each distinct monomial independently.
        // Even monomials t_a^4 and t_a^2 t_b^2 lie in [0, 1]; all others lie in [-1, 1].
        // Bypassed completely when either operand has a zero quadratic block.
        if a_has_quad && b_has_quad {
            let mut deg4_vars = [0usize; V];
            let mut n4 = 0usize;

            for k in 0..V {
                if a_quad_var_nz[k] || b_quad_var_nz[k] {
                    deg4_vars[n4] = k;
                    n4 += 1;
                }
            }

            for ia in 0..n4 {
                let a = deg4_vars[ia];
                let a_qaa_nz = !is_zero_scalar(self.quad[a][a]);
                let b_qaa_nz = !is_zero_scalar(rhs.quad[a][a]);

                if a_qaa_nz && b_qaa_nz {
                    rem += (a_q(a, a) * b_q(a, a)) * sq;
                }

                for ib in (ia + 1)..n4 {
                    let b = deg4_vars[ib];
                    let a_qab_nz = !is_zero_scalar(self.quad[a][b]);
                    let b_qab_nz = !is_zero_scalar(rhs.quad[a][b]);
                    let a_qbb_nz = !is_zero_scalar(self.quad[b][b]);
                    let b_qbb_nz = !is_zero_scalar(rhs.quad[b][b]);

                    if (a_qaa_nz && b_qbb_nz) || (a_qbb_nz && b_qaa_nz) || (a_qab_nz && b_qab_nz) {
                        let mut coeff_aabb = Interval::ZERO;

                        if a_qaa_nz && b_qbb_nz {
                            coeff_aabb += a_q(a, a) * b_q(b, b);
                        }

                        if a_qbb_nz && b_qaa_nz {
                            coeff_aabb += a_q(b, b) * b_q(a, a);
                        }

                        if a_qab_nz && b_qab_nz {
                            coeff_aabb += a_q(a, b) * b_q(a, b);
                        }

                        rem += coeff_aabb * sq;
                    }

                    if (a_qaa_nz && b_qab_nz) || (a_qab_nz && b_qaa_nz) {
                        let mut coeff_aaab = Interval::ZERO;

                        if a_qaa_nz && b_qab_nz {
                            coeff_aaab += a_q(a, a) * b_q(a, b);
                        }

                        if a_qab_nz && b_qaa_nz {
                            coeff_aaab += a_q(a, b) * b_q(a, a);
                        }

                        rem += coeff_aaab * unit;
                    }

                    if (a_qab_nz && b_qbb_nz) || (a_qbb_nz && b_qab_nz) {
                        let mut coeff_abbb = Interval::ZERO;

                        if a_qab_nz && b_qbb_nz {
                            coeff_abbb += a_q(a, b) * b_q(b, b);
                        }

                        if a_qbb_nz && b_qab_nz {
                            coeff_abbb += a_q(b, b) * b_q(a, b);
                        }

                        rem += coeff_abbb * unit;
                    }

                    let c_active = a_qab_nz
                        || b_qab_nz
                        || a_quad_max_col[a] > b
                        || b_quad_max_col[a] > b
                        || a_quad_max_col[b] > b
                        || b_quad_max_col[b] > b;

                    if !c_active {
                        continue;
                    }

                    for ic in (ib + 1)..n4 {
                        let c = deg4_vars[ic];
                        let a_qac_nz = !is_zero_scalar(self.quad[a][c]);
                        let b_qac_nz = !is_zero_scalar(rhs.quad[a][c]);
                        let a_qbc_nz = !is_zero_scalar(self.quad[b][c]);
                        let b_qbc_nz = !is_zero_scalar(rhs.quad[b][c]);
                        let a_qcc_nz = !is_zero_scalar(self.quad[c][c]);
                        let b_qcc_nz = !is_zero_scalar(rhs.quad[c][c]);

                        if (a_qaa_nz && b_qbc_nz)
                            || (a_qbc_nz && b_qaa_nz)
                            || (a_qab_nz && b_qac_nz)
                            || (a_qac_nz && b_qab_nz)
                        {
                            let mut coeff_aabc = Interval::ZERO;

                            if a_qaa_nz && b_qbc_nz {
                                coeff_aabc += a_q(a, a) * b_q(b, c);
                            }

                            if a_qbc_nz && b_qaa_nz {
                                coeff_aabc += a_q(b, c) * b_q(a, a);
                            }

                            if a_qab_nz && b_qac_nz {
                                coeff_aabc += a_q(a, b) * b_q(a, c);
                            }

                            if a_qac_nz && b_qab_nz {
                                coeff_aabc += a_q(a, c) * b_q(a, b);
                            }

                            rem += coeff_aabc * unit;
                        }

                        if (a_qbb_nz && b_qac_nz)
                            || (a_qac_nz && b_qbb_nz)
                            || (a_qab_nz && b_qbc_nz)
                            || (a_qbc_nz && b_qab_nz)
                        {
                            let mut coeff_abbc = Interval::ZERO;

                            if a_qbb_nz && b_qac_nz {
                                coeff_abbc += a_q(b, b) * b_q(a, c);
                            }

                            if a_qac_nz && b_qbb_nz {
                                coeff_abbc += a_q(a, c) * b_q(b, b);
                            }

                            if a_qab_nz && b_qbc_nz {
                                coeff_abbc += a_q(a, b) * b_q(b, c);
                            }

                            if a_qbc_nz && b_qab_nz {
                                coeff_abbc += a_q(b, c) * b_q(a, b);
                            }

                            rem += coeff_abbc * unit;
                        }

                        if (a_qcc_nz && b_qab_nz)
                            || (a_qab_nz && b_qcc_nz)
                            || (a_qac_nz && b_qbc_nz)
                            || (a_qbc_nz && b_qac_nz)
                        {
                            let mut coeff_abcc = Interval::ZERO;

                            if a_qcc_nz && b_qab_nz {
                                coeff_abcc += a_q(c, c) * b_q(a, b);
                            }

                            if a_qab_nz && b_qcc_nz {
                                coeff_abcc += a_q(a, b) * b_q(c, c);
                            }

                            if a_qac_nz && b_qbc_nz {
                                coeff_abcc += a_q(a, c) * b_q(b, c);
                            }

                            if a_qbc_nz && b_qac_nz {
                                coeff_abcc += a_q(b, c) * b_q(a, c);
                            }

                            rem += coeff_abcc * unit;
                        }

                        let d_ab_b = a_qab_nz && b_quad_max_col[c] > c;
                        let d_ab_a = b_qab_nz && a_quad_max_col[c] > c;
                        let d_ac_b = a_qac_nz && b_quad_max_col[b] > c;
                        let d_ac_a = b_qac_nz && a_quad_max_col[b] > c;
                        let d_bc_b = a_qbc_nz && b_quad_max_col[a] > c;
                        let d_bc_a = b_qbc_nz && a_quad_max_col[a] > c;

                        if !(d_ab_b || d_ab_a || d_ac_b || d_ac_a || d_bc_b || d_bc_a) {
                            continue;
                        }

                        let mut max_d = 0usize;

                        if d_ab_b {
                            max_d = max_d.max(b_quad_max_col[c]);
                        }

                        if d_ab_a {
                            max_d = max_d.max(a_quad_max_col[c]);
                        }

                        if d_ac_b {
                            max_d = max_d.max(b_quad_max_col[b]);
                        }

                        if d_ac_a {
                            max_d = max_d.max(a_quad_max_col[b]);
                        }

                        if d_bc_b {
                            max_d = max_d.max(b_quad_max_col[a]);
                        }

                        if d_bc_a {
                            max_d = max_d.max(a_quad_max_col[a]);
                        }

                        for &d in &deg4_vars[(ic + 1)..n4] {
                            if d > max_d {
                                break;
                            }

                            let t1 = d_ab_b && !is_zero_scalar(rhs.quad[c][d]);
                            let t2 = d_ab_a && !is_zero_scalar(self.quad[c][d]);
                            let t3 = d_ac_b && !is_zero_scalar(rhs.quad[b][d]);
                            let t4 = d_ac_a && !is_zero_scalar(self.quad[b][d]);
                            let t5 = d_bc_b && !is_zero_scalar(rhs.quad[a][d]);
                            let t6 = d_bc_a && !is_zero_scalar(self.quad[a][d]);

                            if !(t1 || t2 || t3 || t4 || t5 || t6) {
                                continue;
                            }

                            let mut coeff_abcd = Interval::ZERO;

                            if t1 {
                                coeff_abcd += a_q(a, b) * b_q(c, d);
                            }

                            if t2 {
                                coeff_abcd += a_q(c, d) * b_q(a, b);
                            }

                            if t3 {
                                coeff_abcd += a_q(a, c) * b_q(b, d);
                            }

                            if t4 {
                                coeff_abcd += a_q(b, d) * b_q(a, c);
                            }

                            if t5 {
                                coeff_abcd += a_q(a, d) * b_q(b, c);
                            }

                            if t6 {
                                coeff_abcd += a_q(b, c) * b_q(a, d);
                            }

                            rem += coeff_abcd * unit;
                        }
                    }
                }
            }
        }

        // Remainder cross-terms: P_A * I_B + P_B * I_A + I_A * I_B.
        if rhs.remainder != Interval::ZERO {
            rem += self.poly_enclosure() * rhs.remainder;
        }

        if self.remainder != Interval::ZERO {
            rem += rhs.poly_enclosure() * self.remainder;
            rem += self.remainder * rhs.remainder;
        }

        Self {
            c0,
            linear,
            quad,
            remainder: rem,
        }
    }

    fn square(self) -> Self {
        if self.remainder.is_empty() {
            return Self::empty();
        }

        let unit = unit_interval::<F>();
        let sq = unit_square_interval::<F>();
        let two = int_interval::<F>(2);

        let a0_nz = !is_zero_scalar(self.c0);
        let a0 = if a0_nz {
            point_or_entire(self.c0)
        } else {
            Interval::ZERO
        };
        let two_a0 = two * a0;

        let mut lin_nz = [false; V];
        let mut lin_iv = [Interval::<F>::ZERO; V];
        let mut lin_vars = [0usize; V];
        let mut n_lin = 0usize;
        let mut lin_max_p1 = 0usize;

        for i in 0..V {
            if !is_zero_scalar(self.linear[i]) {
                lin_nz[i] = true;
                lin_iv[i] = point_or_entire(self.linear[i]);
                lin_vars[n_lin] = i;
                n_lin += 1;
                lin_max_p1 = i + 1;
            }
        }

        let has_lin = n_lin > 0;
        let mut quad_var_nz = [false; V];
        let mut quad_max_col = [0usize; V];
        let mut has_quad = false;
        let mut quad_direct_enc = Interval::ZERO;

        for i in 0..V {
            if !is_zero_scalar(self.quad[i][i]) {
                quad_var_nz[i] = true;
                has_quad = true;
                quad_direct_enc += point_or_entire(self.quad[i][i]) * sq;
            }

            for j in (i + 1)..V {
                if !is_zero_scalar(self.quad[i][j]) {
                    quad_var_nz[i] = true;
                    quad_var_nz[j] = true;
                    quad_max_col[i] = j;
                    has_quad = true;
                    quad_direct_enc += point_or_entire(self.quad[i][j]) * unit;
                }
            }
        }

        let q = |i: usize, j: usize| point_or_entire(self.quad[i][j]);

        // Degree 0: a0^2 >= 0.
        let (c0, mut rem) = if a0_nz {
            split_coeff(a0.square())
        } else {
            (zero_scalar(), Interval::ZERO)
        };

        // Degree 1: 2 * a0 * L.
        let mut linear = [zero_scalar(); V];

        if a0_nz && has_lin {
            for &i in &lin_vars[..n_lin] {
                let (mid, delta) = split_coeff(two_a0 * lin_iv[i]);
                linear[i] = mid;
                rem += delta * unit;
            }
        }

        // Degree 2: 2 * a0 * Q + L^2.
        let mut quad = [[zero_scalar(); V]; V];

        if (a0_nz && has_quad) || has_lin {
            for (i, quad_row) in quad.iter_mut().enumerate() {
                let d1 = a0_nz && !is_zero_scalar(self.quad[i][i]);
                let d2 = lin_nz[i];

                if d1 || d2 {
                    let mut diag_sum = Interval::ZERO;

                    if d1 {
                        diag_sum += two_a0 * q(i, i);
                    }

                    if d2 {
                        diag_sum += lin_iv[i].square();
                    }

                    let (mid, delta) = split_coeff(diag_sum);
                    quad_row[i] = mid;
                    rem += delta * sq;
                }

                let row_active =
                    (a0_nz && quad_max_col[i] > i) || (lin_nz[i] && lin_max_p1 > i + 1);

                if !row_active {
                    continue;
                }

                for (j, slot) in quad_row.iter_mut().enumerate().skip(i + 1) {
                    let o1 = a0_nz && !is_zero_scalar(self.quad[i][j]);
                    let o2 = lin_nz[i] && lin_nz[j];

                    if !o1 && !o2 {
                        continue;
                    }

                    let mut off_sum = Interval::ZERO;

                    if o1 {
                        off_sum += two_a0 * q(i, j);
                    }

                    if o2 {
                        off_sum += two * (lin_iv[i] * lin_iv[j]);
                    }

                    let (mid, delta) = split_coeff(off_sum);
                    *slot = mid;
                    rem += delta * unit;
                }
            }
        }

        // Degree 3: 2 * L * Q, exploiting symmetry (half the cross terms of `mul`).
        if has_lin && has_quad {
            let mut deg3_vars = [0usize; V];
            let mut n3 = 0usize;

            for k in 0..V {
                if lin_nz[k] || quad_var_nz[k] {
                    deg3_vars[n3] = k;
                    n3 += 1;
                }
            }

            let mut deg3_rem = Interval::ZERO;

            for ia in 0..n3 {
                let a = deg3_vars[ia];
                let qaa_nz = !is_zero_scalar(self.quad[a][a]);

                if lin_nz[a] && qaa_nz {
                    deg3_rem += (lin_iv[a] * q(a, a)) * unit;
                }

                for ib in (ia + 1)..n3 {
                    let b = deg3_vars[ib];
                    let qab_nz = !is_zero_scalar(self.quad[a][b]);
                    let qbb_nz = !is_zero_scalar(self.quad[b][b]);

                    if (lin_nz[b] && qaa_nz) || (lin_nz[a] && qab_nz) {
                        let mut coeff_aab = Interval::ZERO;

                        if lin_nz[b] && qaa_nz {
                            coeff_aab += lin_iv[b] * q(a, a);
                        }

                        if lin_nz[a] && qab_nz {
                            coeff_aab += lin_iv[a] * q(a, b);
                        }

                        deg3_rem += coeff_aab * unit;
                    }

                    if (lin_nz[a] && qbb_nz) || (lin_nz[b] && qab_nz) {
                        let mut coeff_abb = Interval::ZERO;

                        if lin_nz[a] && qbb_nz {
                            coeff_abb += lin_iv[a] * q(b, b);
                        }

                        if lin_nz[b] && qab_nz {
                            coeff_abb += lin_iv[b] * q(a, b);
                        }

                        deg3_rem += coeff_abb * unit;
                    }

                    let has_a_bc = lin_nz[a] && quad_max_col[b] > b;
                    let has_b_ac = lin_nz[b] && quad_max_col[a] > b;
                    let has_c_ab = qab_nz && lin_max_p1 > b + 1;

                    if has_a_bc || has_b_ac {
                        for &c in &deg3_vars[(ib + 1)..n3] {
                            let t1 = has_a_bc && !is_zero_scalar(self.quad[b][c]);
                            let t2 = has_b_ac && !is_zero_scalar(self.quad[a][c]);
                            let t3 = qab_nz && lin_nz[c];

                            if !(t1 || t2 || t3) {
                                continue;
                            }

                            let mut coeff_abc = Interval::ZERO;

                            if t1 {
                                coeff_abc += lin_iv[a] * q(b, c);
                            }

                            if t2 {
                                coeff_abc += lin_iv[b] * q(a, c);
                            }

                            if t3 {
                                coeff_abc += lin_iv[c] * q(a, b);
                            }

                            deg3_rem += coeff_abc * unit;
                        }
                    } else if has_c_ab {
                        for &c in &lin_vars[..n_lin] {
                            if c > b {
                                deg3_rem += (lin_iv[c] * q(a, b)) * unit;
                            }
                        }
                    }
                }
            }

            rem += two * deg3_rem;
        }

        // Degree 4: Q(t)^2 >= 0 for all t in [-1, 1]^V.
        // Exploits symmetry (half the cross terms, diagonal squares >= 0) and
        // intersects with Q([-1, 1]^V)^2 subset [0, +inf).
        if has_quad {
            let mut deg4_vars = [0usize; V];
            let mut n4 = 0usize;

            for (k, &nz) in quad_var_nz.iter().enumerate() {
                if nz {
                    deg4_vars[n4] = k;
                    n4 += 1;
                }
            }

            let mut deg4_rem = Interval::ZERO;

            for ia in 0..n4 {
                let a = deg4_vars[ia];
                let qaa_nz = !is_zero_scalar(self.quad[a][a]);

                if qaa_nz {
                    deg4_rem += q(a, a).square() * sq;
                }

                for ib in (ia + 1)..n4 {
                    let b = deg4_vars[ib];
                    let qab_nz = !is_zero_scalar(self.quad[a][b]);
                    let qbb_nz = !is_zero_scalar(self.quad[b][b]);

                    if (qaa_nz && qbb_nz) || qab_nz {
                        let mut coeff_aabb = Interval::ZERO;

                        if qaa_nz && qbb_nz {
                            coeff_aabb += two * (q(a, a) * q(b, b));
                        }

                        if qab_nz {
                            coeff_aabb += q(a, b).square();
                        }

                        deg4_rem += coeff_aabb * sq;
                    }

                    if qaa_nz && qab_nz {
                        deg4_rem += (two * (q(a, a) * q(a, b))) * unit;
                    }

                    if qab_nz && qbb_nz {
                        deg4_rem += (two * (q(a, b) * q(b, b))) * unit;
                    }

                    let c_active = qab_nz || quad_max_col[a] > b || quad_max_col[b] > b;

                    if !c_active {
                        continue;
                    }

                    for ic in (ib + 1)..n4 {
                        let c = deg4_vars[ic];
                        let qac_nz = !is_zero_scalar(self.quad[a][c]);
                        let qbc_nz = !is_zero_scalar(self.quad[b][c]);
                        let qcc_nz = !is_zero_scalar(self.quad[c][c]);

                        if (qaa_nz && qbc_nz) || (qab_nz && qac_nz) {
                            let mut half_aabc = Interval::ZERO;

                            if qaa_nz && qbc_nz {
                                half_aabc += q(a, a) * q(b, c);
                            }

                            if qab_nz && qac_nz {
                                half_aabc += q(a, b) * q(a, c);
                            }

                            deg4_rem += (two * half_aabc) * unit;
                        }

                        if (qbb_nz && qac_nz) || (qab_nz && qbc_nz) {
                            let mut half_abbc = Interval::ZERO;

                            if qbb_nz && qac_nz {
                                half_abbc += q(b, b) * q(a, c);
                            }

                            if qab_nz && qbc_nz {
                                half_abbc += q(a, b) * q(b, c);
                            }

                            deg4_rem += (two * half_abbc) * unit;
                        }

                        if (qcc_nz && qab_nz) || (qac_nz && qbc_nz) {
                            let mut half_abcc = Interval::ZERO;

                            if qcc_nz && qab_nz {
                                half_abcc += q(c, c) * q(a, b);
                            }

                            if qac_nz && qbc_nz {
                                half_abcc += q(a, c) * q(b, c);
                            }

                            deg4_rem += (two * half_abcc) * unit;
                        }

                        let d_ab = qab_nz && quad_max_col[c] > c;
                        let d_ac = qac_nz && quad_max_col[b] > c;
                        let d_bc = qbc_nz && quad_max_col[a] > c;

                        if !(d_ab || d_ac || d_bc) {
                            continue;
                        }

                        let mut max_d = 0usize;

                        if d_ab {
                            max_d = max_d.max(quad_max_col[c]);
                        }

                        if d_ac {
                            max_d = max_d.max(quad_max_col[b]);
                        }

                        if d_bc {
                            max_d = max_d.max(quad_max_col[a]);
                        }

                        for &d in &deg4_vars[(ic + 1)..n4] {
                            if d > max_d {
                                break;
                            }

                            let t1 = d_ab && !is_zero_scalar(self.quad[c][d]);
                            let t2 = d_ac && !is_zero_scalar(self.quad[b][d]);
                            let t3 = d_bc && !is_zero_scalar(self.quad[a][d]);

                            if !(t1 || t2 || t3) {
                                continue;
                            }

                            let mut half_abcd = Interval::ZERO;

                            if t1 {
                                half_abcd += q(a, b) * q(c, d);
                            }

                            if t2 {
                                half_abcd += q(a, c) * q(b, d);
                            }

                            if t3 {
                                half_abcd += q(a, d) * q(b, c);
                            }

                            deg4_rem += (two * half_abcd) * unit;
                        }
                    }
                }
            }

            // Because Q(t)^2 >= 0 and Q(t) in quad_direct_enc for all t in [-1, 1]^V,
            // intersecting with quad_direct_enc.square() enforces both Q(t)^2 >= 0
            // and the quadratic range bound without breaking soundness.
            rem += deg4_rem.intersection(quad_direct_enc.square());
        }

        // Remainder cross-terms: 2 * P(t) * I + I^2 (with I^2 >= 0 via Interval::square).
        if self.remainder != Interval::ZERO {
            rem += two * self.poly_enclosure() * self.remainder + self.remainder.square();
        }

        Self {
            c0,
            linear,
            quad,
            remainder: rem,
        }
    }

    fn powi(self, mut exp: u32) -> Self {
        if self.remainder.is_empty() {
            return Self::empty();
        }

        let mut acc = Self::from_interval(Interval::ONE);
        let mut base = self;

        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul(base);
            }

            exp >>= 1;

            if exp > 0 {
                base = base.square();
            }
        }

        acc
    }

    /// Split `self` around `c0 = mid(self.enclosure())`, returning
    /// `(c0_iv, delta, delta_enc)` satisfying `self == c0 + delta` strictly in ℝ.
    fn split_centered(
        &self,
        x_enc: Interval<F>,
    ) -> Result<(Interval<F>, Self, Interval<F>), EnclosureError> {
        let center = x_enc.midpoint().unwrap_or(self.c0);
        let c0_iv = Interval::point(center)?;
        let (d0, d0_rem) = split_coeff(point_or_entire(self.c0) - c0_iv);

        let delta = Self {
            c0: d0,
            linear: self.linear,
            quad: self.quad,
            remainder: self.remainder + d0_rem,
        };

        let delta_enc = delta.enclosure().intersection(x_enc - c0_iv);

        Ok((c0_iv, delta, delta_enc))
    }

    /// Compose 2nd-order expansion `a0 + a1 * delta + a2 * delta^2 + lagrange_rem`.
    fn compose_quadratic(
        delta: Self,
        a0: Interval<F>,
        a1: Interval<F>,
        a2: Interval<F>,
        lagrange_rem: Interval<F>,
    ) -> Self {
        let delta_sq = delta.square();
        let mut out = Self::from_interval(a0)
            .add(delta.scale_interval(a1))
            .add(delta_sq.scale_interval(a2));
        out.remainder += lagrange_rem;
        out
    }

    fn recip(self) -> Result<Self, EnclosureError> {
        let x_enc = self.enclosure();

        if x_enc.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if x_enc.contains_zero() || !x_enc.is_bounded() {
            return Err(EnclosureError::DivisionByZero);
        }

        let (c0, delta, delta_enc) = self.split_centered(x_enc)?;

        if c0.contains_zero() {
            return Err(EnclosureError::DivisionByZero);
        }

        // Exact identity: 1/(c0 + d) = 1/c0 - d/c0^2 + d^2/c0^3 - d^3 / (c0^3 * (c0 + d)).
        let inv_c0 = Interval::ONE.checked_div(c0)?;
        let inv_c0_sq = inv_c0 * inv_c0;
        let inv_c0_cube = inv_c0_sq * inv_c0;
        let inv_x = Interval::ONE.checked_div(x_enc)?;
        let lagrange = -(inv_c0_cube * inv_x * delta_enc.powi(3)?);

        Ok(Self::compose_quadratic(
            delta,
            inv_c0,
            -inv_c0_sq,
            inv_c0_cube,
            lagrange,
        ))
    }

    fn checked_div(self, rhs: Self) -> Result<Self, EnclosureError> {
        Ok(self.mul(rhs.recip()?))
    }

    fn sqrt(self) -> Result<Self, EnclosureError> {
        let x_enc = self.enclosure();

        if x_enc.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if !x_enc.is_bounded() || x_enc.contains_zero() || x_enc.sqrt().is_err() {
            return Err(EnclosureError::OutsideDomain);
        }

        let (c0, delta, delta_enc) = self.split_centered(x_enc)?;
        let sqrt_c0 = c0.sqrt()?;
        let inv_c0 = Interval::ONE.checked_div(c0)?;

        // sqrt(c0 + d) = sqrt(c0) + (1/2) c0^(-1/2) d - (1/8) c0^(-3/2) d^2 + (1/16) xi^(-5/2) d^3.
        let a0 = sqrt_c0;
        let a1 = (sqrt_c0 * inv_c0).checked_div(int_interval::<F>(2))?;
        let a2 = -(sqrt_c0 * inv_c0 * inv_c0).checked_div(int_interval::<F>(8))?;

        let sqrt_x = x_enc.sqrt()?;
        let inv_x = Interval::ONE.checked_div(x_enc)?;
        let lagrange =
            (sqrt_x * inv_x.powi(3)? * delta_enc.powi(3)?).checked_div(int_interval::<F>(16))?;

        Ok(Self::compose_quadratic(delta, a0, a1, a2, lagrange))
    }

    fn exp(self) -> Result<Self, EnclosureError> {
        let x_enc = self.enclosure();

        if x_enc.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if !x_enc.is_bounded() {
            return Ok(Self::from_interval(x_enc.exp()));
        }

        let (c0, delta, delta_enc) = self.split_centered(x_enc)?;
        let exp_c0 = c0.exp();

        let a0 = exp_c0;
        let a1 = exp_c0;
        let a2 = exp_c0.checked_div(int_interval::<F>(2))?;
        let lagrange = x_enc.exp().checked_div(int_interval::<F>(6))? * delta_enc.powi(3)?;

        Ok(Self::compose_quadratic(delta, a0, a1, a2, lagrange))
    }

    fn ln(self) -> Result<Self, EnclosureError> {
        let x_enc = self.enclosure();

        if x_enc.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if !x_enc.is_bounded() || x_enc.contains_zero() || x_enc.sqrt().is_err() {
            return Err(EnclosureError::OutsideDomain);
        }

        let (c0, delta, delta_enc) = self.split_centered(x_enc)?;
        let ln_c0 = c0.ln()?;
        let inv_c0 = Interval::ONE.checked_div(c0)?;
        let inv_c0_sq = inv_c0 * inv_c0;

        // Exact MVT integral remainder: ln(c0 + d) = ln(c0) + d/c0 - d^2/(2 c0^2) + d^3/(3 c0^2 xi).
        let a0 = ln_c0;
        let a1 = inv_c0;
        let a2 = -inv_c0_sq.checked_div(int_interval::<F>(2))?;
        let inv_x = Interval::ONE.checked_div(x_enc)?;
        let lagrange =
            (inv_c0_sq * inv_x * delta_enc.powi(3)?).checked_div(int_interval::<F>(3))?;

        Ok(Self::compose_quadratic(delta, a0, a1, a2, lagrange))
    }

    fn trig(self, is_cos: bool) -> Result<Self, EnclosureError> {
        let x_enc = self.enclosure();

        if x_enc.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if !x_enc.is_bounded() {
            let enclosed = if is_cos { x_enc.cos() } else { x_enc.sin() };
            return Ok(Self::from_interval(enclosed));
        }

        let (c0, delta, delta_enc) = self.split_centered(x_enc)?;
        let s0 = c0.sin();
        let k0 = c0.cos();
        let two = int_interval::<F>(2);
        let six = int_interval::<F>(6);

        let (a0, a1, a2, deriv3) = if is_cos {
            (k0, -s0, (-k0).checked_div(two)?, x_enc.sin())
        } else {
            (s0, k0, (-s0).checked_div(two)?, -x_enc.cos())
        };

        let lagrange = deriv3.checked_div(six)? * delta_enc.powi(3)?;

        Ok(Self::compose_quadratic(delta, a0, a1, a2, lagrange))
    }
}

// ── Multivariate 2nd-Order Certified Typed Taylor Model & Domain ─────────────

/// Parameter-space tracker for constructing [`MultiTaylorModel`] variables
/// across `V` independent physical parameters sharing scalar precision `F`.
///
/// Each coordinate `0..V` can carry its own physical quantity kind (for example,
/// `Resistance` on axes `0` and `1`, and `Voltage` on axis `2`). Registered
/// axis domains can also map physical sample points or sub-enclosures back into
/// normalized coordinates $t \in [-1, 1]^V$ for [`MultiTaylorModel::eval_normalized`].
#[must_use]
pub struct MultiTaylorDomain<F: EnclosureScalar, const V: usize> {
    axes: [Option<Interval<F>>; V],
}

impl<F: EnclosureScalar, const V: usize> Copy for MultiTaylorDomain<F, V> {}

impl<F: EnclosureScalar, const V: usize> Clone for MultiTaylorDomain<F, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: EnclosureScalar, const V: usize> PartialEq for MultiTaylorDomain<F, V> {
    fn eq(&self, other: &Self) -> bool {
        self.axes == other.axes
    }
}

impl<F: EnclosureScalar, const V: usize> Eq for MultiTaylorDomain<F, V> {}

impl<F: EnclosureScalar, const V: usize> fmt::Debug for MultiTaylorDomain<F, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiTaylorDomain")
            .field("axes", &self.axes)
            .finish()
    }
}

impl<F: EnclosureScalar, const V: usize> Default for MultiTaylorDomain<F, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: EnclosureScalar, const V: usize> MultiTaylorDomain<F, V> {
    /// Create an empty `V`-axis parameter domain with no axes bound yet.
    #[inline]
    pub const fn new() -> Self {
        Self { axes: [None; V] }
    }

    /// Bind parameter axis `index` (`0..V`) to a bounded, nonempty physical
    /// enclosure `domain` and return the corresponding typed variable model.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if `index >= V` or `domain` is
    /// unbounded / overflows, or [`EnclosureError::Empty`] if `domain` is empty.
    pub fn variable<Q: EnclosureValue<Scalar = F>>(
        &mut self,
        index: usize,
        domain: Enclosure<Q>,
    ) -> Result<MultiTaylorModel<Q, V>, EnclosureError> {
        let model = MultiTaylorModel::variable(index, domain)?;
        self.axes[index] = Some(domain.into_inner());

        Ok(model)
    }

    /// Construct a typed constant [`MultiTaylorModel`] compatible with this domain.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::NaN`] or [`EnclosureError::InfinitePoint`] if
    /// `value` is non-finite.
    pub fn constant<Q: EnclosureValue<Scalar = F>>(
        &self,
        value: Q,
    ) -> Result<MultiTaylorModel<Q, V>, EnclosureError> {
        MultiTaylorModel::constant(value)
    }

    /// Return the canonical-SI interval registered on axis `index`, if bound.
    #[inline]
    #[must_use]
    pub fn axis_interval(&self, index: usize) -> Option<Interval<F>> {
        self.axes.get(index).copied().flatten()
    }

    /// Map a physical sample value on axis `index` to its certified normalized
    /// coordinate interval $t_{\text{index}} \subseteq [-1, 1]$.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::NaN`] or [`EnclosureError::InfinitePoint`] if
    /// `value` is non-finite, or [`EnclosureError::OutsideDomain`] if `index >= V`,
    /// axis `index` is unbound, or `value` lies outside the axis domain.
    pub fn normalize_axis<Q: EnclosureValue<Scalar = F>>(
        &self,
        index: usize,
        value: Q,
    ) -> Result<Interval<F>, EnclosureError> {
        let pt = Interval::point(value.into_endpoint())?;
        let axis = self
            .axis_interval(index)
            .ok_or(EnclosureError::OutsideDomain)?;

        if !axis.contains(value.into_endpoint()) {
            return Err(EnclosureError::OutsideDomain);
        }

        normalize_subinterval(axis, pt)
    }

    /// Map a physical sub-enclosure on axis `index` to its certified normalized
    /// sub-interval $t_{\text{index}} \subseteq [-1, 1]$.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if `index >= V`, axis `index`
    /// is unbound, or `sub` is not a subset of the axis domain.
    pub fn normalize_enclosure<Q: EnclosureValue<Scalar = F>>(
        &self,
        index: usize,
        sub: Enclosure<Q>,
    ) -> Result<Interval<F>, EnclosureError> {
        let axis = self
            .axis_interval(index)
            .ok_or(EnclosureError::OutsideDomain)?;

        if sub.is_empty() {
            return Ok(Interval::empty());
        }

        if !sub.into_inner().is_subset_of(axis) {
            return Err(EnclosureError::OutsideDomain);
        }

        normalize_subinterval(axis, sub.into_inner())
    }
}

/// Multivariate 2nd-order certified typed Taylor Model over the normalized
/// hypercube $t \in [-1, 1]^V$ for worst-case corner analysis (WCA).
///
/// Represents
/// $$f(t_0, \dots, t_{V-1}) \in c_0 + \sum_{i=0}^{V-1} l_i t_i + \sum_{0 \le i \le j < V} q_{ij} t_i t_j + I_{\mathrm{rem}}$$
/// in canonical SI coordinates of `Y`, with every floating-point rounding error,
/// degree-3/4 truncation cross-term, and elementary Lagrange remainder
/// rigorously enclosed in $I_{\mathrm{rem}}$.
///
/// Each input axis `0..V` can carry a distinct physical unit when constructed
/// via [`MultiTaylorModel::variable`] or [`MultiTaylorDomain::variable`]:
///
/// ```
/// use thaum::f64::*;
/// use thaum_interval::{Enclosure, MultiTaylorDomain, MultiTaylorModel};
///
/// let mut dom = MultiTaylorDomain::<f64, 3>::new();
/// let r1 = dom.variable(0, Enclosure::from_bounds(950.0 * ohm, 1050.0 * ohm)?)?;
/// let r2 = dom.variable(1, Enclosure::from_bounds(950.0 * ohm, 1050.0 * ohm)?)?;
/// let v_in = dom.variable(2, Enclosure::from_bounds(9.8 * volt, 10.2 * volt)?)?;
///
/// let v_out: MultiTaylorModel<Voltage, 3> = v_in * r2.checked_div(r1 + r2)?;
/// assert!(v_out.enclosure().contains(5.0 * volt));
/// # Ok::<(), thaum_interval::EnclosureError>(())
/// ```
///
/// Physical output kinds are enforced at compile time:
///
/// ```compile_fail
/// use thaum::f64::*;
/// use thaum_interval::{Enclosure, MultiTaylorModel};
///
/// let a = MultiTaylorModel::<Length, 2>::variable(
///     0,
///     Enclosure::from_bounds(1.0 * meter, 2.0 * meter).unwrap(),
/// ).unwrap();
/// let b = MultiTaylorModel::<Time, 2>::variable(
///     1,
///     Enclosure::from_bounds(1.0 * second, 2.0 * second).unwrap(),
/// ).unwrap();
/// let _ = a + b;
/// ```
#[must_use]
pub struct MultiTaylorModel<Y: EnclosureValue, const V: usize> {
    core: MultiCore<Y::Scalar, V>,
    _output: PhantomData<fn() -> Y>,
}

impl<Y: EnclosureValue, const V: usize> Copy for MultiTaylorModel<Y, V> {}

impl<Y: EnclosureValue, const V: usize> Clone for MultiTaylorModel<Y, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Y: EnclosureValue, const V: usize> PartialEq for MultiTaylorModel<Y, V> {
    fn eq(&self, other: &Self) -> bool {
        self.core == other.core
    }
}

impl<Y: EnclosureValue, const V: usize> fmt::Debug for MultiTaylorModel<Y, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiTaylorModel")
            .field("output_kind", &Y::KIND)
            .field("c0", &self.core.c0)
            .field("linear", &self.core.linear)
            .field("quad", &self.core.quad)
            .field("remainder", &self.core.remainder)
            .finish()
    }
}

impl<Y: EnclosureValue, const V: usize> MultiTaylorModel<Y, V> {
    #[inline]
    const fn from_core(core: MultiCore<Y::Scalar, V>) -> Self {
        Self {
            core,
            _output: PhantomData,
        }
    }

    /// Construct an independent typed variable $x_i(t_i) = m_i + r_i t_i$ on
    /// normalized axis `index` (`0..V`) over a bounded, nonempty `domain`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if `index >= V`, `domain` is
    /// unbounded, or its half-width overflows, or [`EnclosureError::Empty`] if
    /// `domain` is empty.
    pub fn variable(index: usize, domain: Enclosure<Y>) -> Result<Self, EnclosureError> {
        Ok(Self::from_core(MultiCore::variable(
            index,
            domain.into_inner(),
        )?))
    }

    /// Construct a certified constant multivariate Taylor Model from a finite
    /// physical value.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::NaN`] if `value` is NaN or
    /// [`EnclosureError::InfinitePoint`] if `value` is infinite.
    pub fn constant(value: Y) -> Result<Self, EnclosureError> {
        Ok(Self::from_core(MultiCore::constant(value.into_endpoint())?))
    }

    /// Construct a certified constant multivariate Taylor Model enclosing an
    /// arbitrary physical [`Enclosure`].
    pub fn from_enclosure(enclosure: Enclosure<Y>) -> Self {
        Self::from_core(MultiCore::from_interval(enclosure.into_inner()))
    }

    /// Constant polynomial term $c_0$ as a typed physical quantity.
    #[inline]
    #[must_use]
    pub fn constant_term(&self) -> Y {
        Y::from_endpoint(self.core.c0)
    }

    /// Constant polynomial term $c_0$ in canonical SI coordinates.
    #[inline]
    #[must_use]
    pub const fn constant_si(&self) -> Y::Scalar {
        self.core.c0
    }

    /// Linear coefficients $[l_0, \dots, l_{V-1}]$ in canonical SI coordinates.
    #[inline]
    #[must_use]
    pub const fn linear_coeffs(&self) -> &[Y::Scalar; V] {
        &self.core.linear
    }

    /// Upper-triangular quadratic coefficients $q_{ij}$ ($0 \le i \le j < V$)
    /// in canonical SI coordinates (lower triangle $i > j$ is always zero).
    #[inline]
    #[must_use]
    pub const fn quad_coeffs(&self) -> &[[Y::Scalar; V]; V] {
        &self.core.quad
    }

    /// Certified outward-rounded remainder interval $I_{\mathrm{rem}}$ in
    /// canonical SI coordinates.
    #[inline]
    pub const fn remainder_interval(&self) -> Interval<Y::Scalar> {
        self.core.remainder
    }

    /// Certified range enclosure over the full normalized hypercube
    /// $t \in [-1, 1]^V$, combining exact 1D diagonal quadratic extrema,
    /// bilinear factorization, and certified $O(V^2)$ partial-derivative
    /// monotonicity reduction.
    #[inline]
    pub fn enclosure(&self) -> Enclosure<Y> {
        Enclosure::from_interval(self.core.enclosure())
    }

    /// Certified evaluation over a normalized sub-box
    /// $t = (t_0, \dots, t_{V-1}) \subseteq [-1, 1]^V$.
    #[inline]
    pub fn eval_normalized(&self, t: &[Interval<Y::Scalar>; V]) -> Enclosure<Y> {
        Enclosure::from_interval(self.core.eval_normalized(t))
    }

    /// Tighter certified range enclosure obtained by pinning certified monotone
    /// axes to their extremal endpoints and subdividing each remaining non-monotone
    /// axis of $[-1, 1]^V$ into `subdivisions_per_axis` equal pieces when
    /// $\text{subdivisions\_per\_axis}^{V_{\text{non-mono}}} \le 4096$, falling
    /// back to [`Self::enclosure`] otherwise.
    #[inline]
    pub fn enclosure_subdivided(&self, subdivisions_per_axis: usize) -> Enclosure<Y> {
        Enclosure::from_interval(self.core.enclosure_subdivided(subdivisions_per_axis))
    }

    /// Certified square `self * self`, preserving the registered squared physical kind.
    #[inline]
    pub fn square(self) -> MultiTaylorModel<<Y as Mul<Y>>::Output, V>
    where
        Y: Mul<Y>,
        <Y as Mul<Y>>::Output: EnclosureValue<Scalar = Y::Scalar>,
    {
        MultiTaylorModel::from_core(self.core.square())
    }

    /// Certified scaling by a typed interval factor `Enclosure<R>`.
    #[inline]
    pub fn scale<R>(self, factor: Enclosure<R>) -> MultiTaylorModel<<Y as Mul<R>>::Output, V>
    where
        R: EnclosureValue<Scalar = Y::Scalar>,
        Y: Mul<R>,
        <Y as Mul<R>>::Output: EnclosureValue<Scalar = Y::Scalar>,
    {
        MultiTaylorModel::from_core(self.core.scale_interval(factor.into_inner()))
    }

    /// Certified reciprocal `1 / self`, preserving registered reciprocal kinds
    /// (for example `Resistance` -> `ElectricalConductance`).
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `self` is empty or
    /// [`EnclosureError::DivisionByZero`] if `self.enclosure()` contains zero
    /// or is unbounded.
    #[allow(clippy::type_complexity)]
    pub fn recip(
        self,
    ) -> Result<MultiTaylorModel<<<Y as Div<Y>>::Output as Div<Y>>::Output, V>, EnclosureError>
    where
        Y: Div<Y>,
        <Y as Div<Y>>::Output: thaum::One + Div<Y>,
        <<Y as Div<Y>>::Output as Div<Y>>::Output: EnclosureValue<Scalar = Y::Scalar>,
    {
        Ok(MultiTaylorModel::from_core(self.core.recip()?))
    }

    /// Certified typed division `self / rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `rhs` is empty or
    /// [`EnclosureError::DivisionByZero`] if `rhs.enclosure()` contains zero or
    /// is unbounded.
    pub fn checked_div<R>(
        self,
        rhs: MultiTaylorModel<R, V>,
    ) -> Result<MultiTaylorModel<<Y as Div<R>>::Output, V>, EnclosureError>
    where
        R: EnclosureValue<Scalar = Y::Scalar>,
        Y: Div<R>,
        <Y as Div<R>>::Output: EnclosureValue<Scalar = Y::Scalar>,
    {
        Ok(MultiTaylorModel::from_core(
            self.core.checked_div(rhs.core)?,
        ))
    }

    /// Certified square root $\sqrt{M(t)}$, preserving registered root kinds
    /// (for example `Area` -> `Length`).
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `self` is empty or
    /// [`EnclosureError::OutsideDomain`] if `self.enclosure()` is not strictly
    /// positive and bounded.
    pub fn sqrt(self) -> Result<MultiTaylorModel<Y::Root, V>, EnclosureError>
    where
        Y: EnclosureRoot,
        Y::Root: EnclosureValue<Scalar = Y::Scalar>,
    {
        Ok(MultiTaylorModel::from_core(self.core.sqrt()?))
    }
}

impl<Y: DimensionlessEnclosure, const V: usize> MultiTaylorModel<Y, V> {
    /// Certified non-negative integer power `self^exp`.
    #[inline]
    pub fn powi(self, exp: u32) -> Self {
        Self::from_core(self.core.powi(exp))
    }

    /// Certified exponential $\exp(M(t))$.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `self` is empty.
    pub fn exp(self) -> Result<Self, EnclosureError> {
        Ok(Self::from_core(self.core.exp()?))
    }

    /// Certified natural logarithm $\ln(M(t))$.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `self` is empty or
    /// [`EnclosureError::OutsideDomain`] if `self.enclosure()` is not strictly
    /// positive and bounded.
    pub fn ln(self) -> Result<Self, EnclosureError> {
        Ok(Self::from_core(self.core.ln()?))
    }
}

impl<Y: TrigEnclosure, const V: usize> MultiTaylorModel<Y, V> {
    /// Certified sine $\sin(M(t))$ for dimensionless values and typed angles.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `self` is empty.
    pub fn sin(self) -> Result<MultiTaylorModel<Y::Output, V>, EnclosureError> {
        Ok(MultiTaylorModel::from_core(self.core.trig(false)?))
    }

    /// Certified cosine $\cos(M(t))$ for dimensionless values and typed angles.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] if `self` is empty.
    pub fn cos(self) -> Result<MultiTaylorModel<Y::Output, V>, EnclosureError> {
        Ok(MultiTaylorModel::from_core(self.core.trig(true)?))
    }
}

impl<Y, R, const V: usize> Add<MultiTaylorModel<R, V>> for MultiTaylorModel<Y, V>
where
    Y: EnclosureValue + Add<R>,
    R: EnclosureValue<Scalar = Y::Scalar>,
    <Y as Add<R>>::Output: EnclosureValue<Scalar = Y::Scalar>,
{
    type Output = MultiTaylorModel<<Y as Add<R>>::Output, V>;

    fn add(self, rhs: MultiTaylorModel<R, V>) -> Self::Output {
        MultiTaylorModel::from_core(self.core.add(rhs.core))
    }
}

impl<Y, R, const V: usize> Sub<MultiTaylorModel<R, V>> for MultiTaylorModel<Y, V>
where
    Y: EnclosureValue + Sub<R>,
    R: EnclosureValue<Scalar = Y::Scalar>,
    <Y as Sub<R>>::Output: EnclosureValue<Scalar = Y::Scalar>,
{
    type Output = MultiTaylorModel<<Y as Sub<R>>::Output, V>;

    fn sub(self, rhs: MultiTaylorModel<R, V>) -> Self::Output {
        MultiTaylorModel::from_core(self.core.sub(rhs.core))
    }
}

impl<Y, R, const V: usize> Mul<MultiTaylorModel<R, V>> for MultiTaylorModel<Y, V>
where
    Y: EnclosureValue + Mul<R>,
    R: EnclosureValue<Scalar = Y::Scalar>,
    <Y as Mul<R>>::Output: EnclosureValue<Scalar = Y::Scalar>,
{
    type Output = MultiTaylorModel<<Y as Mul<R>>::Output, V>;

    fn mul(self, rhs: MultiTaylorModel<R, V>) -> Self::Output {
        MultiTaylorModel::from_core(self.core.mul(rhs.core))
    }
}

impl<Y, const V: usize> Neg for MultiTaylorModel<Y, V>
where
    Y: EnclosureValue + Neg,
    <Y as Neg>::Output: EnclosureValue<Scalar = Y::Scalar>,
{
    type Output = MultiTaylorModel<<Y as Neg>::Output, V>;

    fn neg(self) -> Self::Output {
        MultiTaylorModel::from_core(self.core.neg())
    }
}
