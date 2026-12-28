use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;
use core::ops::Div;

use thaum::{Arithmetic, Coordinate, QuantitySpace, RealScalar, Zero};

use super::HyperDual;
use crate::{DifferentiationError as Error, LinearizationError};

/// Primal value together with its exact first and second derivatives for a
/// univariate typed physical mapping `X -> Y`.
#[must_use]
pub struct SecondDerivative<X: Coordinate, Y: Coordinate<Scalar = X::Scalar>> {
    /// Model output `f(x)` at the evaluation point.
    pub value: Y,
    /// First derivative `df / dx` in canonical SI coordinates (`Y_si / X_si`).
    pub first_si: X::Scalar,
    /// Second derivative `d²f / dx²` in canonical SI coordinates (`Y_si / X_si²`).
    pub second_si: X::Scalar,
    _input: PhantomData<fn(X) -> X>,
}

impl<X: Coordinate, Y: Coordinate<Scalar = X::Scalar>> Clone for SecondDerivative<X, Y> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<X: Coordinate, Y: Coordinate<Scalar = X::Scalar>> Copy for SecondDerivative<X, Y> {}

impl<X: Coordinate, Y: Coordinate<Scalar = X::Scalar> + PartialEq> PartialEq
    for SecondDerivative<X, Y>
{
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
            && self.first_si == other.first_si
            && self.second_si == other.second_si
    }
}

impl<X: Coordinate, Y: Coordinate<Scalar = X::Scalar> + fmt::Debug> fmt::Debug
    for SecondDerivative<X, Y>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecondDerivative")
            .field("value", &self.value)
            .field("first_si", &self.first_si)
            .field("second_si", &self.second_si)
            .finish()
    }
}

impl<X: Coordinate, Y: Coordinate<Scalar = X::Scalar>> SecondDerivative<X, Y> {
    /// Primal output value `f(x)`.
    #[inline]
    #[must_use]
    pub fn value(&self) -> Y {
        self.value
    }

    /// First derivative `df / dx` in canonical SI coordinates.
    #[inline]
    #[must_use]
    pub fn first_si(&self) -> X::Scalar {
        self.first_si
    }

    /// Second derivative `d²f / dx²` in canonical SI coordinates.
    #[inline]
    #[must_use]
    pub fn second_si(&self) -> X::Scalar {
        self.second_si
    }

    /// Typed first derivative `df / dx`, using the registered quotient kind `Y / X`.
    #[inline]
    #[must_use]
    pub fn first<D>(&self) -> D
    where
        Y: Div<X, Output = D>,
        D: Coordinate<Scalar = X::Scalar>,
    {
        D::from_si(self.first_si)
    }

    /// Typed second derivative `d²f / dx²`, using the registered quotient kinds `(Y / X) / X`.
    #[inline]
    #[must_use]
    pub fn second<D1, D2>(&self) -> D2
    where
        Y: Div<X, Output = D1>,
        D1: Div<X, Output = D2>,
        D2: Coordinate<Scalar = X::Scalar>,
    {
        D2::from_si(self.second_si)
    }

    /// First-order directional change `f'(x) · dx`, typed as `Y`.
    #[inline]
    #[must_use]
    pub fn directional_first(&self, dx: X) -> Y {
        Y::from_si(self.first_si * dx.into_si())
    }

    /// Second-order curvature contribution `f''(x) · dx²`, typed as `Y`.
    #[inline]
    #[must_use]
    pub fn directional_second(&self, dx: X) -> Y {
        let h = dx.into_si();

        Y::from_si(self.second_si * h * h)
    }

    /// Second-order Taylor approximation `f(x) + f'(x) dx + ½ f''(x) dx²`, typed as `Y`.
    #[inline]
    #[must_use]
    pub fn taylor_second_order(&self, dx: X) -> Y {
        let h = dx.into_si();
        let half = X::Scalar::from_f64(0.5);
        let delta = h * (self.first_si + half * self.second_si * h);

        Y::from_si(self.value.into_si() + delta)
    }
}

/// Evaluate a scalar SI model together with its exact first and second derivatives
/// at a typed input `at`, returning a typed [`SecondDerivative<X, Y>`].
///
/// The closure receives `at.into_si()` seeded as [`HyperDual::variable`] and
/// returns the model output in canonical SI units of `Y`.
///
/// # Errors
///
/// Returns [`Error::NonFinite`] if `at`, the primal output, or either derivative
/// is non-finite.
pub fn second_derivative<X, Y>(
    model: impl Fn(HyperDual<X::Scalar>) -> HyperDual<X::Scalar>,
    at: X,
) -> Result<SecondDerivative<X, Y>, Error>
where
    X: Coordinate,
    Y: Coordinate<Scalar = X::Scalar>,
{
    try_second_derivative(|x| Ok::<_, core::convert::Infallible>(model(x)), at)
        .map_err(LinearizationError::into_differentiation)
}

/// Fallible version of [`second_derivative`], preserving the model's error type.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] with [`Error::NonFinite`] if `at`,
/// the primal output, or either derivative is non-finite.
pub fn try_second_derivative<X, Y, E>(
    model: impl Fn(HyperDual<X::Scalar>) -> Result<HyperDual<X::Scalar>, E>,
    at: X,
) -> Result<SecondDerivative<X, Y>, LinearizationError<E>>
where
    X: Coordinate,
    Y: Coordinate<Scalar = X::Scalar>,
{
    let x_si = at.into_si();

    if !x_si.is_finite() {
        return Err(Error::NonFinite.into());
    }

    let out = model(HyperDual::variable(x_si)).map_err(LinearizationError::Model)?;

    if !out.is_finite() {
        return Err(Error::NonFinite.into());
    }

    Ok(SecondDerivative {
        value: Y::from_si(out.value),
        first_si: out.eps1,
        second_si: out.eps12,
        _input: PhantomData,
    })
}

/// Primal value, canonical-SI gradient, and symmetric canonical-SI Hessian for a
/// scalar physical model over a typed [`QuantitySpace`].
#[must_use]
pub struct TypedHessian<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> {
    /// Model output `f(state)` evaluated at the expansion point.
    pub value: Y,
    /// Gradient vector `∇f(state)` in canonical SI coordinates.
    pub gradient_si: S::Array<S::Scalar>,
    /// Symmetric `N × N` Hessian matrix `H[i][j] = ∂²f / (∂x_i ∂x_j)` in canonical SI coordinates.
    pub hessian_si: S::Array<S::Array<S::Scalar>>,
    /// Number of model evaluations performed (`N * (N + 1) / 2` for forward
    /// [`HyperDual`] Hessians, or `N` for Forward-over-Reverse Hessians).
    pub evaluations: usize,
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> Clone for TypedHessian<S, Y> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> Copy for TypedHessian<S, Y> {}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar> + PartialEq> PartialEq
    for TypedHessian<S, Y>
{
    fn eq(&self, other: &Self) -> bool {
        if self.value != other.value
            || self.evaluations != other.evaluations
            || self.gradient_si.as_ref() != other.gradient_si.as_ref()
        {
            return false;
        }

        self.hessian_si
            .as_ref()
            .iter()
            .zip(other.hessian_si.as_ref())
            .all(|(a, b)| a.as_ref() == b.as_ref())
    }
}

struct HessianMatrixDebug<'a, S: QuantitySpace>(&'a S::Array<S::Array<S::Scalar>>);

impl<S: QuantitySpace> fmt::Debug for HessianMatrixDebug<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut list = f.debug_list();

        for row in self.0.as_ref() {
            list.entry(&row.as_ref());
        }

        list.finish()
    }
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar> + fmt::Debug> fmt::Debug
    for TypedHessian<S, Y>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TypedHessian")
            .field("value", &self.value)
            .field("gradient_si", &self.gradient_si.as_ref())
            .field("hessian_si", &HessianMatrixDebug::<S>(&self.hessian_si))
            .field("evaluations", &self.evaluations)
            .finish()
    }
}

impl<S: QuantitySpace, Y: Coordinate<Scalar = S::Scalar>> TypedHessian<S, Y> {
    /// Canonical-SI Hessian entry `(row, col)`.
    #[inline]
    #[must_use]
    pub fn entry_si(&self, row: usize, col: usize) -> S::Scalar {
        self.hessian_si.as_ref()[row].as_ref()[col]
    }

    /// First-order directional derivative `∇f(state) · dx`, typed as `Y`.
    #[must_use]
    pub fn directional_derivative(&self, dx: S) -> Y {
        let dx_coords = dx.into_coordinates();
        let mut sum = S::Scalar::zero();

        for (&g, &d) in self.gradient_si.as_ref().iter().zip(dx_coords.as_ref()) {
            sum += g * d;
        }

        Y::from_si(sum)
    }

    /// Bilinear Hessian quadratic form `uᵀ H v`, typed as `Y`.
    #[must_use]
    pub fn quadratic_form(&self, u: S, v: S) -> Y {
        let u_coords = u.into_coordinates();
        let v_coords = v.into_coordinates();
        let mut total = S::Scalar::zero();

        for (&ui, row) in u_coords.as_ref().iter().zip(self.hessian_si.as_ref()) {
            let mut row_dot = S::Scalar::zero();

            for (&hij, &vj) in row.as_ref().iter().zip(v_coords.as_ref()) {
                row_dot += hij * vj;
            }

            total += ui * row_dot;
        }

        Y::from_si(total)
    }

    /// Second-order Taylor approximation `f(state) + ∇f(state) · dx + ½ dxᵀ H dx`, typed as `Y`.
    #[must_use]
    pub fn taylor_second_order(&self, dx: S) -> Y {
        let dx_coords = dx.into_coordinates();
        let mut first = S::Scalar::zero();
        let mut second = S::Scalar::zero();

        for ((&di, &gi), row) in dx_coords
            .as_ref()
            .iter()
            .zip(self.gradient_si.as_ref())
            .zip(self.hessian_si.as_ref())
        {
            first += gi * di;

            let mut row_dot = S::Scalar::zero();

            for (&hij, &dj) in row.as_ref().iter().zip(dx_coords.as_ref()) {
                row_dot += hij * dj;
            }

            second += di * row_dot;
        }

        let half = S::Scalar::from_f64(0.5);

        Y::from_si(self.value.into_si() + first + half * second)
    }
}

/// Compute the value, gradient, and exact symmetric Hessian of a scalar physical model
/// over a [`QuantitySpace`] `S`, evaluating the upper triangle (`N * (N + 1) / 2` calls).
///
/// The closure receives `state`'s canonical SI coordinates seeded with [`HyperDual`]
/// components and returns the output in canonical SI units of `Y`.
///
/// # Errors
///
/// Returns [`Error::EmptySpace`] if `S::DIMENSION == 0`, [`Error::NonFinite`] if
/// any input coordinate, primal output, gradient entry, or Hessian entry is non-finite,
/// or [`Error::InconsistentModel`] if the primal output differs across passes.
pub fn hessian<S, Y>(
    model: impl Fn(S::Array<HyperDual<S::Scalar>>) -> HyperDual<S::Scalar>,
    state: S,
) -> Result<TypedHessian<S, Y>, Error>
where
    S: QuantitySpace,
    Y: Coordinate<Scalar = S::Scalar>,
{
    try_hessian(|x| Ok::<_, core::convert::Infallible>(model(x)), state)
        .map_err(LinearizationError::into_differentiation)
}

/// Fallible version of [`hessian`], preserving the model's error type.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `S::DIMENSION == 0`, any input,
/// output, gradient, or Hessian entry is non-finite, or primal outputs disagree
/// across passes.
pub fn try_hessian<S, Y, E>(
    model: impl Fn(S::Array<HyperDual<S::Scalar>>) -> Result<HyperDual<S::Scalar>, E>,
    state: S,
) -> Result<TypedHessian<S, Y>, LinearizationError<E>>
where
    S: QuantitySpace,
    Y: Coordinate<Scalar = S::Scalar>,
{
    let dim = S::DIMENSION;

    if dim == 0 {
        return Err(Error::EmptySpace.into());
    }

    let coords = state.into_coordinates();

    if !coords.as_ref().iter().all(|x| x.is_finite()) {
        return Err(Error::NonFinite.into());
    }

    let mut seeds = S::splat(HyperDual::ZERO);

    for (dst, &x) in seeds.as_mut().iter_mut().zip(coords.as_ref()) {
        *dst = HyperDual::constant(x);
    }

    let mut primal: Option<S::Scalar> = None;
    let mut gradient_si = S::splat(S::Scalar::zero());
    let mut hessian_si = S::splat(S::splat(S::Scalar::zero()));
    let mut evaluations = 0usize;

    for i in 0..dim {
        seeds.as_mut()[i] = HyperDual::variable(coords.as_ref()[i]);

        let diag = model(seeds).map_err(LinearizationError::Model)?;
        evaluations += 1;

        if !diag.is_finite() {
            return Err(Error::NonFinite.into());
        }

        if let Some(prev) = primal {
            if diag.value != prev {
                return Err(Error::InconsistentModel.into());
            }
        } else {
            primal = Some(diag.value);
        }

        gradient_si.as_mut()[i] = diag.eps1;
        hessian_si.as_mut()[i].as_mut()[i] = diag.eps12;

        seeds.as_mut()[i] = HyperDual::partial1(coords.as_ref()[i]);

        for j in (i + 1)..dim {
            seeds.as_mut()[j] = HyperDual::partial2(coords.as_ref()[j]);

            let mixed = model(seeds).map_err(LinearizationError::Model)?;
            seeds.as_mut()[j] = HyperDual::constant(coords.as_ref()[j]);
            evaluations += 1;

            if !mixed.is_finite() {
                return Err(Error::NonFinite.into());
            }

            if let Some(prev) = primal
                && mixed.value != prev
            {
                return Err(Error::InconsistentModel.into());
            }

            hessian_si.as_mut()[i].as_mut()[j] = mixed.eps12;
            hessian_si.as_mut()[j].as_mut()[i] = mixed.eps12;
        }

        seeds.as_mut()[i] = HyperDual::constant(coords.as_ref()[i]);
    }

    Ok(TypedHessian {
        value: Y::from_si(primal.ok_or(Error::EmptySpace)?),
        gradient_si,
        hessian_si,
        evaluations,
    })
}

/// Primal value, gradient vector, and row-major symmetric Hessian for a
/// runtime-sized scalar model over `&[F]`.
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct DynamicHessian<F> {
    /// Model output evaluated at the expansion point.
    pub value: F,
    /// Gradient vector `∇f(x)` of length `dim`.
    pub gradient: Vec<F>,
    /// Row-major `dim × dim` symmetric Hessian matrix `H[i * dim + j] = ∂²f / (∂x_i ∂x_j)`.
    pub hessian: Vec<F>,
    /// Number of model evaluations performed (`dim * (dim + 1) / 2` for forward
    /// [`HyperDual`] Hessians, or `dim` for Forward-over-Reverse Hessians).
    pub evaluations: usize,
    pub(super) dim: usize,
}

impl<F: RealScalar> DynamicHessian<F> {
    /// Input space dimension.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Borrow row `row` of the symmetric Hessian (`length == self.dim()`).
    #[inline]
    #[must_use]
    pub fn row(&self, row: usize) -> &[F] {
        let start = row * self.dim;

        &self.hessian[start..start + self.dim]
    }

    /// Hessian entry `(row, col)`.
    #[inline]
    #[must_use]
    pub fn entry(&self, row: usize, col: usize) -> F {
        self.hessian[row * self.dim + col]
    }

    /// First-order directional derivative `∇f(x) · dx`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidStep`] if `dx.len() != self.dim()`.
    pub fn directional_derivative(&self, dx: &[F]) -> Result<F, Error> {
        if dx.len() != self.dim {
            return Err(Error::InvalidStep);
        }

        let mut sum = F::zero();

        for (&g, &d) in self.gradient.iter().zip(dx) {
            sum += g * d;
        }

        Ok(sum)
    }

    /// Bilinear Hessian quadratic form `uᵀ H v`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidStep`] if `u.len() != self.dim()` or `v.len() != self.dim()`.
    pub fn quadratic_form(&self, u: &[F], v: &[F]) -> Result<F, Error> {
        if u.len() != self.dim || v.len() != self.dim {
            return Err(Error::InvalidStep);
        }

        let mut total = F::zero();

        for (row, &ui) in u.iter().enumerate() {
            let mut row_dot = F::zero();

            for (&hij, &vj) in self.row(row).iter().zip(v) {
                row_dot += hij * vj;
            }

            total += ui * row_dot;
        }

        Ok(total)
    }

    /// Second-order Taylor approximation `f(x) + ∇f(x) · dx + ½ dxᵀ H dx`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidStep`] if `dx.len() != self.dim()`.
    pub fn taylor_second_order(&self, dx: &[F]) -> Result<F, Error> {
        if dx.len() != self.dim {
            return Err(Error::InvalidStep);
        }

        let mut first = F::zero();
        let mut second = F::zero();

        for (row, (&di, &gi)) in dx.iter().zip(&self.gradient).enumerate() {
            first += gi * di;

            let mut row_dot = F::zero();

            for (&hij, &dj) in self.row(row).iter().zip(dx) {
                row_dot += hij * dj;
            }

            second += di * row_dot;
        }

        Ok(self.value + first + F::from_f64(0.5) * second)
    }
}

/// Compute the value, gradient, and exact symmetric Hessian of a runtime-sized
/// scalar model `f(&[HyperDual<F>]) -> HyperDual<F>` in `n * (n + 1) / 2` passes.
///
/// # Errors
///
/// Returns [`Error::EmptySpace`] if `state` is empty, [`Error::NonFinite`] if
/// any input, primal output, gradient entry, or Hessian entry is non-finite, or
/// [`Error::InconsistentModel`] if the primal value changes across passes.
pub fn hessian_dynamic<F: RealScalar>(
    model: impl Fn(&[HyperDual<F>]) -> HyperDual<F>,
    state: &[F],
) -> Result<DynamicHessian<F>, Error> {
    try_hessian_dynamic(|x| Ok::<_, core::convert::Infallible>(model(x)), state)
        .map_err(LinearizationError::into_differentiation)
}

/// Fallible runtime-sized Hessian computation over `&[F]`.
///
/// # Errors
///
/// Returns [`LinearizationError::Model`] if `model` returns an error, or
/// [`LinearizationError::Differentiation`] if `state` is empty, any input,
/// primal output, gradient entry, or Hessian entry is non-finite, or primal
/// outputs disagree across passes.
pub fn try_hessian_dynamic<F: RealScalar, E>(
    model: impl Fn(&[HyperDual<F>]) -> Result<HyperDual<F>, E>,
    state: &[F],
) -> Result<DynamicHessian<F>, LinearizationError<E>> {
    let dim = state.len();

    if dim == 0 {
        return Err(Error::EmptySpace.into());
    }

    if !state.iter().all(|x| x.is_finite()) {
        return Err(Error::NonFinite.into());
    }

    let mut seeds: Vec<HyperDual<F>> = state.iter().copied().map(HyperDual::constant).collect();
    let mut gradient = vec![F::zero(); dim];
    let mut hessian = vec![F::zero(); dim * dim];
    let mut primal: Option<F> = None;
    let mut evaluations = 0usize;

    for i in 0..dim {
        seeds[i] = HyperDual::variable(state[i]);

        let diag = model(&seeds).map_err(LinearizationError::Model)?;
        evaluations += 1;

        if !diag.is_finite() {
            return Err(Error::NonFinite.into());
        }

        if let Some(prev) = primal {
            if diag.value != prev {
                return Err(Error::InconsistentModel.into());
            }
        } else {
            primal = Some(diag.value);
        }

        gradient[i] = diag.eps1;
        hessian[i * dim + i] = diag.eps12;

        seeds[i] = HyperDual::partial1(state[i]);

        for j in (i + 1)..dim {
            seeds[j] = HyperDual::partial2(state[j]);

            let mixed = model(&seeds).map_err(LinearizationError::Model)?;
            seeds[j] = HyperDual::constant(state[j]);
            evaluations += 1;

            if !mixed.is_finite() {
                return Err(Error::NonFinite.into());
            }

            if let Some(prev) = primal
                && mixed.value != prev
            {
                return Err(Error::InconsistentModel.into());
            }

            hessian[i * dim + j] = mixed.eps12;
            hessian[j * dim + i] = mixed.eps12;
        }

        seeds[i] = HyperDual::constant(state[i]);
    }

    Ok(DynamicHessian {
        value: primal.ok_or(Error::EmptySpace)?,
        gradient,
        hessian,
        evaluations,
        dim,
    })
}
