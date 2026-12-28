use broomstick_interval::conversion::Endpoint;

use crate::{EnclosureError, EnclosureScalar, Interval};

#[inline]
pub(super) fn zero_scalar<F: EnclosureScalar>() -> F {
    Interval::<F>::ZERO.upper().unwrap()
}

#[inline]
pub(super) fn unit_interval<F: EnclosureScalar>() -> Interval<F> {
    (-Interval::ONE).hull(Interval::ONE)
}

#[inline]
pub(super) fn unit_square_interval<F: EnclosureScalar>() -> Interval<F> {
    Interval::ZERO.hull(Interval::ONE)
}

#[inline]
pub(super) fn point_or_entire<F: EnclosureScalar>(value: F) -> Interval<F> {
    Interval::point(value).unwrap_or_else(|_| Interval::entire())
}

#[inline]
pub(super) fn neg_scalar<F: EnclosureScalar>(value: F) -> F {
    let neg_iv = -point_or_entire(value);
    neg_iv.lower().unwrap_or_else(zero_scalar)
}

#[inline]
pub(super) fn is_zero_scalar<F: EnclosureScalar>(value: F) -> bool {
    Endpoint::from_float(value).is_zero()
}

#[inline]
pub(super) fn is_point_interval<F: EnclosureScalar>(iv: Interval<F>) -> bool {
    iv.endpoints().is_some_and(|(lo, hi)| lo == hi)
}

#[inline]
pub(super) fn scalar_eq<F: EnclosureScalar>(a: F, b: F) -> bool {
    match (Interval::point(a), Interval::point(b)) {
        (Ok(ia), Ok(ib)) => ia == ib,
        _ => false,
    }
}

/// Split an interval coefficient `iv` into a finite midpoint `c` and a certified
/// residual `delta = iv - point(c)` satisfying `iv ⊆ c + delta`.
#[inline]
pub(super) fn split_coeff<F: EnclosureScalar>(iv: Interval<F>) -> (F, Interval<F>) {
    if let Some(mid) = iv.midpoint()
        && let Ok(pt) = Interval::point(mid)
    {
        return (mid, iv - pt);
    }

    (zero_scalar(), iv)
}

/// Convert a small non-negative integer `n` into an exact singleton `Interval<F>`.
#[inline]
pub(super) fn int_interval<F: EnclosureScalar>(n: usize) -> Interval<F> {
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

pub(super) fn domain_center_and_radius<F: EnclosureScalar>(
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

pub(super) fn normalize_subinterval<F: EnclosureScalar>(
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
