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
        let sq = unit_square_interval::<F>();
        let c0 = point_or_entire(self.c0);

        let mut direct = c0;

        for i in 0..V {
            direct += point_or_entire(self.linear[i]) * unit;
            direct += point_or_entire(self.quad[i][i]) * sq;

            for &qij in self.quad[i].iter().skip(i + 1) {
                direct += point_or_entire(qij) * unit;
            }
        }

        let refined = self.eval_poly_on_box(&[unit; V]);

        refined.intersection(direct)
    }

    #[inline]
    fn enclosure(&self) -> Interval<F> {
        self.poly_enclosure() + self.remainder
    }

    fn eval_poly_on_box(&self, t: &[Interval<F>; V]) -> Interval<F> {
        if t.iter().any(|ti| ti.is_empty()) {
            return Interval::empty();
        }

        let c0 = point_or_entire(self.c0);

        // Form 1: exact 1D diagonal quadratic bounds + direct off-diagonal products.
        let mut diag_form = c0;

        for (i, &ti) in t.iter().enumerate() {
            let li = point_or_entire(self.linear[i]);
            let qii = point_or_entire(self.quad[i][i]);
            diag_form += eval_diag_quadratic(li, qii, ti);

            for (j, &tj) in t.iter().enumerate().skip(i + 1) {
                diag_form += point_or_entire(self.quad[i][j]) * ti * tj;
            }
        }

        // Form 2: bilinearly factored evaluation c0 + sum_i t_i * (l_i + q_ii * t_i + sum_{j>i} q_ij * t_j).
        let mut factored = c0;

        for (i, &ti) in t.iter().enumerate() {
            let mut inner = point_or_entire(self.linear[i]) + point_or_entire(self.quad[i][i]) * ti;

            for (j, &tj) in t.iter().enumerate().skip(i + 1) {
                inner += point_or_entire(self.quad[i][j]) * tj;
            }

            factored += ti * inner;
        }

        diag_form.intersection(factored)
    }

    fn eval_normalized(&self, t: &[Interval<F>; V]) -> Interval<F> {
        if self.remainder.is_empty() || t.iter().any(|ti| ti.is_empty()) {
            return Interval::empty();
        }

        let evaluated = self.eval_poly_on_box(t) + self.remainder;
        let unit = unit_interval::<F>();

        if t.iter().all(|ti| ti.is_subset_of(unit)) {
            evaluated.intersection(self.enclosure())
        } else {
            evaluated
        }
    }

    fn enclosure_subdivided(&self, subdivisions_per_axis: usize) -> Interval<F> {
        const MAX_CELLS: usize = 4096;

        let base = self.enclosure();

        if subdivisions_per_axis <= 1 || V == 0 || self.remainder.is_empty() {
            return base;
        }

        let Ok(v_u32) = u32::try_from(V) else {
            return base;
        };

        let Some(total_cells) = subdivisions_per_axis.checked_pow(v_u32) else {
            return base;
        };

        if total_cells > MAX_CELLS {
            return base;
        }

        let unit = unit_interval::<F>();
        let k_iv = int_interval::<F>(subdivisions_per_axis);
        let two = int_interval::<F>(2);
        let mut hull = Interval::empty();
        let mut t_box = [unit; V];

        for cell in 0..total_cells {
            let mut rem_idx = cell;

            for slot in &mut t_box {
                let axis_idx = rem_idx % subdivisions_per_axis;
                rem_idx /= subdivisions_per_axis;

                let i0 = int_interval::<F>(axis_idx);
                let i1 = int_interval::<F>(axis_idx + 1);
                let lo = (two * i0)
                    .checked_div(k_iv)
                    .unwrap_or_else(|_| Interval::entire())
                    - Interval::ONE;
                let hi = (two * i1)
                    .checked_div(k_iv)
                    .unwrap_or_else(|_| Interval::entire())
                    - Interval::ONE;

                *slot = lo.hull(hi).intersection(unit);
            }

            hull = hull.hull(self.eval_poly_on_box(&t_box));
        }

        (hull + self.remainder).intersection(base)
    }

    fn neg(self) -> Self {
        let mut linear = [zero_scalar(); V];
        let mut quad = [[zero_scalar(); V]; V];

        for (i, slot) in linear.iter_mut().enumerate() {
            *slot = neg_scalar(self.linear[i]);
        }

        for (i, row) in quad.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate().skip(i) {
                *slot = neg_scalar(self.quad[i][j]);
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
            let sum = point_or_entire(self.linear[i]) + point_or_entire(rhs.linear[i]);
            let (mid, delta) = split_coeff(sum);
            *slot = mid;
            rem += delta * unit;
        }

        for (i, row) in quad.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate().skip(i) {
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
            let diff = point_or_entire(self.linear[i]) - point_or_entire(rhs.linear[i]);
            let (mid, delta) = split_coeff(diff);
            *slot = mid;
            rem += delta * unit;
        }

        for (i, row) in quad.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate().skip(i) {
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
            let prod = point_or_entire(self.linear[i]) * factor;
            let (mid, delta) = split_coeff(prod);
            *slot = mid;
            rem += delta * unit;
        }

        for (i, row) in quad.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate().skip(i) {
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

        let a0 = point_or_entire(self.c0);
        let b0 = point_or_entire(rhs.c0);
        let a_lin = |i: usize| point_or_entire(self.linear[i]);
        let b_lin = |i: usize| point_or_entire(rhs.linear[i]);
        let a_q = |i: usize, j: usize| point_or_entire(self.quad[i][j]);
        let b_q = |i: usize, j: usize| point_or_entire(rhs.quad[i][j]);

        // Degree 0.
        let (c0, d0) = split_coeff(a0 * b0);
        let mut rem = d0;

        // Degree 1.
        let mut linear = [zero_scalar(); V];

        for (i, slot) in linear.iter_mut().enumerate() {
            let sum = a0 * b_lin(i) + b0 * a_lin(i);
            let (mid, delta) = split_coeff(sum);
            *slot = mid;
            rem += delta * unit;
        }

        // Degree 2 (upper triangle i <= j).
        let mut quad = [[zero_scalar(); V]; V];

        for (i, quad_row) in quad.iter_mut().enumerate() {
            let diag_sum = a0 * b_q(i, i) + b0 * a_q(i, i) + a_lin(i) * b_lin(i);
            let (mid, delta) = split_coeff(diag_sum);
            quad_row[i] = mid;
            rem += delta * sq;

            for (j, slot) in quad_row.iter_mut().enumerate().skip(i + 1) {
                let off_sum =
                    a0 * b_q(i, j) + b0 * a_q(i, j) + a_lin(i) * b_lin(j) + a_lin(j) * b_lin(i);
                let (mid, delta) = split_coeff(off_sum);
                *slot = mid;
                rem += delta * unit;
            }
        }

        // Degree 3 cross-terms (L_A * Q_B + L_B * Q_A), grouped by distinct sorted
        // monomial triple (a <= b <= c) so cancelling terms cancel before sweeping
        // each distinct monomial independently into `rem`.
        // Every degree-3 monomial on [-1, 1]^V has exact range [-1, 1].
        for a in 0..V {
            let coeff_aaa = a_lin(a) * b_q(a, a) + b_lin(a) * a_q(a, a);
            rem += coeff_aaa * unit;

            for b in (a + 1)..V {
                let coeff_aab = a_lin(b) * b_q(a, a)
                    + b_lin(b) * a_q(a, a)
                    + a_lin(a) * b_q(a, b)
                    + b_lin(a) * a_q(a, b);
                let coeff_abb = a_lin(a) * b_q(b, b)
                    + b_lin(a) * a_q(b, b)
                    + a_lin(b) * b_q(a, b)
                    + b_lin(b) * a_q(a, b);
                rem += coeff_aab * unit;
                rem += coeff_abb * unit;

                for c in (b + 1)..V {
                    let coeff_abc = a_lin(a) * b_q(b, c)
                        + b_lin(a) * a_q(b, c)
                        + a_lin(b) * b_q(a, c)
                        + b_lin(b) * a_q(a, c)
                        + a_lin(c) * b_q(a, b)
                        + b_lin(c) * a_q(a, b);
                    rem += coeff_abc * unit;
                }
            }
        }

        // Degree 4 cross-terms (Q_A * Q_B), grouped by distinct sorted 4-tuple
        // (a <= b <= c <= d), sweeping each distinct monomial independently.
        // Even monomials t_a^4 and t_a^2 t_b^2 lie in [0, 1]; all others lie in [-1, 1].
        for a in 0..V {
            rem += (a_q(a, a) * b_q(a, a)) * sq;

            for b in (a + 1)..V {
                let coeff_aabb =
                    a_q(a, a) * b_q(b, b) + a_q(b, b) * b_q(a, a) + a_q(a, b) * b_q(a, b);
                let coeff_aaab = a_q(a, a) * b_q(a, b) + a_q(a, b) * b_q(a, a);
                let coeff_abbb = a_q(a, b) * b_q(b, b) + a_q(b, b) * b_q(a, b);
                rem += coeff_aabb * sq;
                rem += coeff_aaab * unit;
                rem += coeff_abbb * unit;

                for c in (b + 1)..V {
                    let coeff_aabc = a_q(a, a) * b_q(b, c)
                        + a_q(b, c) * b_q(a, a)
                        + a_q(a, b) * b_q(a, c)
                        + a_q(a, c) * b_q(a, b);
                    let coeff_abbc = a_q(b, b) * b_q(a, c)
                        + a_q(a, c) * b_q(b, b)
                        + a_q(a, b) * b_q(b, c)
                        + a_q(b, c) * b_q(a, b);
                    let coeff_abcc = a_q(c, c) * b_q(a, b)
                        + a_q(a, b) * b_q(c, c)
                        + a_q(a, c) * b_q(b, c)
                        + a_q(b, c) * b_q(a, c);
                    rem += coeff_aabc * unit;
                    rem += coeff_abbc * unit;
                    rem += coeff_abcc * unit;

                    for d in (c + 1)..V {
                        let coeff_abcd = a_q(a, b) * b_q(c, d)
                            + a_q(c, d) * b_q(a, b)
                            + a_q(a, c) * b_q(b, d)
                            + a_q(b, d) * b_q(a, c)
                            + a_q(a, d) * b_q(b, c)
                            + a_q(b, c) * b_q(a, d);
                        rem += coeff_abcd * unit;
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

    #[inline]
    fn square(self) -> Self {
        self.mul(self)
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
    /// bilinear factorization, and direct monomial bounds.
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

    /// Tighter certified range enclosure obtained by subdividing each axis of
    /// $[-1, 1]^V$ into `subdivisions_per_axis` equal pieces when
    /// $\text{subdivisions\_per\_axis}^V \le 4096$, falling back to
    /// [`Self::enclosure`] otherwise.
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
