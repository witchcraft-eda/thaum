use core::fmt;
use core::marker::PhantomData;
use core::ops::{Add, Div, Mul, Neg, Sub};

use broomstick_interval::TaylorModel as RawTaylorModel;

use super::helpers::{domain_center_and_radius, normalize_subinterval, scalar_eq};
use super::{DimensionlessEnclosure, TrigEnclosure};
use crate::{Enclosure, EnclosureError, EnclosureRoot, EnclosureValue, Interval};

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
