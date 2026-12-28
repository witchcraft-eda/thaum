use core::fmt;
use core::marker::PhantomData;
use core::ops::{Add, Div, Mul, Neg, Sub};

use super::helpers::normalize_subinterval;
use super::multi_enclosure::MultiCore;
use super::{DimensionlessEnclosure, TrigEnclosure};
use crate::{Enclosure, EnclosureError, EnclosureRoot, EnclosureScalar, EnclosureValue, Interval};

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
