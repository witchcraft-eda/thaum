//! Certified typed 1D Interval Newton root finding and global root isolation.
//!
//! Operates directly on typed physical [`Enclosure`] values with compile-time
//! derivative-unit verification (`Y / D = X`).

#![forbid(unsafe_code)]

use alloc::vec::Vec;
use core::cmp::Ordering;
use core::ops::{Div, Sub};

use super::{Enclosure, EnclosureError, EnclosureValue, Endpoint, Split};
use thaum::{Coordinate, Magnitude, RealScalar};

/// Certification status of a 1D interval Newton root enclosure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootCertification {
    /// A unique simple root is mathematically certified to exist inside the enclosure.
    Unique,
    /// A root may exist inside the enclosure (for example a multiple root or uncertified split).
    Possible,
    /// The domain was mathematically proven to contain no roots.
    Empty,
}

/// Certified root enclosure returned by [`interval_newton`] and [`interval_newton_all`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootEnclosure<X: EnclosureValue> {
    /// Enclosing interval of the root, or [`Enclosure::empty`] when [`RootCertification::Empty`].
    pub enclosure: Enclosure<X>,
    /// Rigorous existence and uniqueness verdict for [`Self::enclosure`].
    pub certification: RootCertification,
    /// Number of interval Newton iterations performed to produce this enclosure.
    pub iterations: usize,
}

/// Stopping tolerances and work budgets for [`interval_newton`] and [`interval_newton_all`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntervalNewtonOptions {
    /// Maximum interval Newton iterations per candidate interval.
    pub max_iterations: usize,
    /// Maximum interval splits or bisections performed by [`interval_newton_all`].
    pub max_subdivisions: usize,
    /// Absolute width stopping tolerance in canonical SI units.
    pub abs_tol_si: f64,
    /// Relative width stopping tolerance scaled by `max(|lower|, |upper|)`.
    pub rel_tol: f64,
}

impl Default for IntervalNewtonOptions {
    fn default() -> Self {
        Self {
            max_iterations: 64,
            max_subdivisions: 256,
            abs_tol_si: 1e-14,
            rel_tol: 1e-13,
        }
    }
}

fn validate_options(options: IntervalNewtonOptions) -> Result<(), EnclosureError> {
    if options.abs_tol_si.is_nan() || options.rel_tol.is_nan() {
        return Err(EnclosureError::NaN);
    }

    if !options.abs_tol_si.is_finite() || !options.rel_tol.is_finite() {
        return Err(EnclosureError::InfinitePoint);
    }

    if options.abs_tol_si < 0.0 || options.rel_tol < 0.0 {
        return Err(EnclosureError::OutsideDomain);
    }

    Ok(())
}

fn enclosure_contains_zero<Q: EnclosureValue>(enc: Enclosure<Q>) -> bool {
    enc.inner
        .endpoints()
        .is_some_and(|(lo, hi)| lo <= Endpoint::ZERO && hi >= Endpoint::ZERO)
}

fn is_exact_zero<Q: EnclosureValue>(enc: Enclosure<Q>) -> bool {
    enc.inner
        .endpoints()
        .is_some_and(|(lo, hi)| lo.is_zero() && hi.is_zero())
}

fn width_and_scale_si<X>(enc: Enclosure<X>) -> Option<(f64, f64)>
where
    X: EnclosureValue + Coordinate<Scalar = <X as EnclosureValue>::Scalar> + Sub<Output = X>,
    <X as EnclosureValue>::Scalar: RealScalar,
{
    let (lo, hi) = enc.bounds()?;
    let width = enc.width()?;

    let lo_f64 = RealScalar::to_f64(Coordinate::into_si(lo));
    let hi_f64 = RealScalar::to_f64(Coordinate::into_si(hi));
    let width_f64 = RealScalar::to_f64(Coordinate::into_si(width));
    let scale_f64 = Magnitude::abs(lo_f64).max(Magnitude::abs(hi_f64));

    Some((width_f64, scale_f64))
}

fn is_converged<X>(enc: Enclosure<X>, options: IntervalNewtonOptions) -> bool
where
    X: EnclosureValue + Coordinate<Scalar = <X as EnclosureValue>::Scalar> + Sub<Output = X>,
    <X as EnclosureValue>::Scalar: RealScalar,
{
    let Some((width, scale)) = width_and_scale_si(enc) else {
        return true;
    };

    let limit = options.abs_tol_si.max(options.rel_tol * scale);

    width <= limit
}

fn strict_bisect<Q: EnclosureValue>(enc: Enclosure<Q>) -> Option<(Enclosure<Q>, Enclosure<Q>)> {
    let (left, right) = enc.bisect()?;

    if left == enc || right == enc {
        return None;
    }

    Some((left, right))
}

fn order_pair<Q: EnclosureValue>(a: Enclosure<Q>, b: Enclosure<Q>) -> (Enclosure<Q>, Enclosure<Q>) {
    let cmp = match (a.inner.endpoints(), b.inner.endpoints()) {
        (Some((a_lo, _)), Some((b_lo, _))) => a_lo.partial_cmp(&b_lo).unwrap_or(Ordering::Equal),
        _ => Ordering::Equal,
    };

    if cmp.is_gt() { (b, a) } else { (a, b) }
}

fn certify_unique_step<X, Y, D>(
    current: Enclosure<X>,
    newton_box: Enclosure<X>,
    f_mid: Enclosure<Y>,
    d_k: Enclosure<D>,
) -> bool
where
    X: EnclosureValue,
    Y: EnclosureValue<Scalar = X::Scalar>,
    D: EnclosureValue<Scalar = X::Scalar>,
{
    if enclosure_contains_zero(d_k) || !newton_box.is_bounded() {
        return false;
    }

    let (Some((x_lo, x_hi)), Some((n_lo, n_hi))) =
        (current.inner.endpoints(), newton_box.inner.endpoints())
    else {
        return false;
    };

    let strict_interior = n_lo > x_lo && n_hi < x_hi;
    let subset_shrinking = x_lo < x_hi && newton_box.is_subset_of(current) && newton_box != current;
    let exact_point = x_lo == x_hi && is_exact_zero(f_mid);

    strict_interior || subset_shrinking || exact_point
}

fn probe_around<X>(enc: Enclosure<X>, initial: Enclosure<X>) -> Option<Enclosure<X>>
where
    X: EnclosureValue + Coordinate<Scalar = <X as EnclosureValue>::Scalar>,
    <X as EnclosureValue>::Scalar: RealScalar,
{
    let (lo, hi) = enc.bounds()?;

    let lo_f = RealScalar::to_f64(Coordinate::into_si(lo));
    let hi_f = RealScalar::to_f64(Coordinate::into_si(hi));
    let eps = RealScalar::to_f64(<<X as EnclosureValue>::Scalar as RealScalar>::EPSILON);
    let scale = Magnitude::abs(lo_f).max(Magnitude::abs(hi_f));
    let pad = (64.0 * eps * scale).max(64.0 * eps);

    let probe_lo = lo_f - pad;
    let probe_hi = hi_f + pad;

    if !probe_lo.is_finite() || !probe_hi.is_finite() {
        return None;
    }

    let lo_q = X::from_si(<<X as EnclosureValue>::Scalar as RealScalar>::from_f64(
        probe_lo,
    ));
    let hi_q = X::from_si(<<X as EnclosureValue>::Scalar as RealScalar>::from_f64(
        probe_hi,
    ));
    let probe = Enclosure::from_bounds(lo_q, hi_q)
        .ok()?
        .intersection(initial);

    (probe.is_bounded() && probe != enc).then_some(probe)
}

fn try_certify_probe<X, Y, D>(
    f: &(impl Fn(Enclosure<X>) -> Result<Enclosure<Y>, EnclosureError> + ?Sized),
    df: &(impl Fn(Enclosure<X>) -> Result<Enclosure<D>, EnclosureError> + ?Sized),
    merged: &[RootEnclosure<X>],
    idx: usize,
    refined: RootEnclosure<X>,
    initial: Enclosure<X>,
    options: IntervalNewtonOptions,
) -> Option<RootEnclosure<X>>
where
    X: EnclosureValue + Coordinate<Scalar = <X as EnclosureValue>::Scalar> + Sub<Output = X>,
    <X as EnclosureValue>::Scalar: RealScalar,
    Y: EnclosureValue<Scalar = <X as EnclosureValue>::Scalar>
        + Coordinate<Scalar = <X as EnclosureValue>::Scalar>
        + Div<D, Output = X>,
    D: EnclosureValue<Scalar = <X as EnclosureValue>::Scalar>,
{
    let probe = probe_around(refined.enclosure, initial)?;

    let overlaps_other = merged
        .iter()
        .enumerate()
        .any(|(j, other)| j != idx && probe.overlaps(other.enclosure));

    if overlaps_other {
        return None;
    }

    let d_probe = df(probe).ok()?;

    if enclosure_contains_zero(d_probe) {
        return None;
    }

    let probed = interval_newton(f, df, probe, options).ok()?;

    if probed.certification != RootCertification::Unique {
        return None;
    }

    Some(RootEnclosure {
        enclosure: probed.enclosure,
        certification: RootCertification::Unique,
        iterations: merged[idx]
            .iterations
            .saturating_add(refined.iterations)
            .saturating_add(probed.iterations),
    })
}

/// Certified 1D Interval Newton root solver preserving physical quantity kinds.
///
/// Given a continuously differentiable scalar function `f: X -> Y` and its interval
/// derivative enclosure `df: X -> D` satisfying `Y / D = X`, contracts `initial`
/// using the extended interval Newton operator `N(X_k, m) = m - F(m) / F'(X_k)`.
///
/// Returns:
/// - [`RootCertification::Unique`] when Moore's criterion (`0 ∉ F'(X_k)` and
///   `N(X_k, m)` strictly contracts inside `X_k`) proves a unique simple root.
/// - [`RootCertification::Empty`] when `0 ∉ F(X_k)` or `X_k ∩ N(X_k, m) = ∅`
///   proves no root exists in `initial`.
/// - [`RootCertification::Possible`] when a root cannot be certified unique
///   (such as a multiple root or a multi-root split; use [`interval_newton_all`]
///   to isolate multiple roots).
///
/// ```
/// use thaum::f64::*;
/// use thaum_interval::{
///     Enclosure, IntervalNewtonOptions, RootCertification, interval_newton,
/// };
///
/// let half_k = Enclosure::point(5.0 * newton / meter)?;
/// let k = Enclosure::point(10.0 * newton / meter)?;
/// let target = Enclosure::point(20.0 * joule)?;
///
/// let root = interval_newton(
///     |x: Enclosure<Length>| Ok(half_k * x.square() - target),
///     |x: Enclosure<Length>| Ok(k * x),
///     Enclosure::from_bounds(0.5 * meter, 4.0 * meter)?,
///     IntervalNewtonOptions::default(),
/// )?;
///
/// assert_eq!(root.certification, RootCertification::Unique);
/// assert!(root.enclosure.contains(2.0 * meter));
/// # Ok::<(), thaum_interval::EnclosureError>(())
/// ```
///
/// # Errors
///
/// Returns [`EnclosureError::NaN`], [`EnclosureError::InfinitePoint`], or
/// [`EnclosureError::OutsideDomain`] if `options` contains invalid tolerances or
/// `initial` is unbounded, or propagates any [`EnclosureError`] returned by `f` or `df`.
pub fn interval_newton<X, Y, D>(
    f: impl Fn(Enclosure<X>) -> Result<Enclosure<Y>, EnclosureError>,
    df: impl Fn(Enclosure<X>) -> Result<Enclosure<D>, EnclosureError>,
    initial: Enclosure<X>,
    options: IntervalNewtonOptions,
) -> Result<RootEnclosure<X>, EnclosureError>
where
    X: EnclosureValue + Coordinate<Scalar = <X as EnclosureValue>::Scalar> + Sub<Output = X>,
    <X as EnclosureValue>::Scalar: RealScalar,
    Y: EnclosureValue<Scalar = <X as EnclosureValue>::Scalar>
        + Coordinate<Scalar = <X as EnclosureValue>::Scalar>
        + Div<D, Output = X>,
    D: EnclosureValue<Scalar = <X as EnclosureValue>::Scalar>,
{
    validate_options(options)?;

    if initial.is_empty() {
        return Ok(RootEnclosure {
            enclosure: Enclosure::empty(),
            certification: RootCertification::Empty,
            iterations: 0,
        });
    }

    if !initial.is_bounded() {
        return Err(EnclosureError::InfinitePoint);
    }

    let mut current = initial;
    let mut certified_unique = false;
    let mut iterations = 0;
    let mut prev_converged = false;

    for iter in 0..options.max_iterations {
        iterations = iter + 1;

        let f_x = f(current)?;

        if !f_x.contains_zero() {
            return Ok(RootEnclosure {
                enclosure: Enclosure::empty(),
                certification: RootCertification::Empty,
                iterations,
            });
        }

        let mid = current.midpoint().ok_or(EnclosureError::InfinitePoint)?;
        let mid_enc = Enclosure::point(mid)?;
        let f_m = f(mid_enc)?;
        let d_k = df(current)?;

        match f_m.div_split(d_k) {
            Split::Empty => {
                return Ok(RootEnclosure {
                    enclosure: Enclosure::empty(),
                    certification: RootCertification::Empty,
                    iterations,
                });
            }
            Split::One(q) => {
                let newton_box = mid_enc - q;
                let next = current.intersection(newton_box);

                if next.is_empty() {
                    return Ok(RootEnclosure {
                        enclosure: Enclosure::empty(),
                        certification: RootCertification::Empty,
                        iterations,
                    });
                }

                if !certified_unique && certify_unique_step(current, newton_box, f_m, d_k) {
                    certified_unique = true;
                }

                let stalled = next == current;
                current = next;

                if stalled {
                    break;
                }

                if is_converged(current, options) {
                    if certified_unique || prev_converged || enclosure_contains_zero(d_k) {
                        break;
                    }

                    prev_converged = true;
                }
            }
            Split::Two(q1, q2) => {
                let x1 = current.intersection(mid_enc - q1);
                let x2 = current.intersection(mid_enc - q2);

                let keep1 = !x1.is_empty() && f(x1)?.contains_zero();
                let keep2 = !x2.is_empty() && f(x2)?.contains_zero();

                match (keep1, keep2) {
                    (false, false) => {
                        return Ok(RootEnclosure {
                            enclosure: Enclosure::empty(),
                            certification: RootCertification::Empty,
                            iterations,
                        });
                    }
                    (true, false) => {
                        let stalled = x1 == current;
                        current = x1;

                        if stalled || is_converged(current, options) {
                            break;
                        }
                    }
                    (false, true) => {
                        let stalled = x2 == current;
                        current = x2;

                        if stalled || is_converged(current, options) {
                            break;
                        }
                    }
                    (true, true) => {
                        return Ok(RootEnclosure {
                            enclosure: current,
                            certification: RootCertification::Possible,
                            iterations,
                        });
                    }
                }
            }
        }
    }

    if !certified_unique && !f(current)?.contains_zero() {
        return Ok(RootEnclosure {
            enclosure: Enclosure::empty(),
            certification: RootCertification::Empty,
            iterations,
        });
    }

    let certification = if certified_unique {
        RootCertification::Unique
    } else {
        RootCertification::Possible
    };

    Ok(RootEnclosure {
        enclosure: current,
        certification,
        iterations,
    })
}

/// Global certified 1D Interval Newton root finder isolating all roots in `initial`.
///
/// Combines Interval Newton contraction, extended [`Enclosure::div_split`] branch
/// separation, and [`Enclosure::bisect`] subdivision (bounded by
/// [`IntervalNewtonOptions::max_subdivisions`]) to discard root-free regions and
/// return all surviving root enclosures sorted by ascending lower endpoint.
///
/// Mismatched derivative units are rejected at compile time (here `f: Length -> Energy`
/// requires `df: Length -> Force`, not `Velocity`):
///
/// ```compile_fail
/// use thaum::f64::*;
/// use thaum_interval::{Enclosure, IntervalNewtonOptions, interval_newton_all};
///
/// let half_k = Enclosure::point(5.0 * newton / meter).unwrap();
/// let target = Enclosure::point(20.0 * joule).unwrap();
/// let initial = Enclosure::from_bounds(-4.0 * meter, 4.0 * meter).unwrap();
///
/// let _ = interval_newton_all(
///     |x: Enclosure<Length>| Ok(half_k * x.square() - target),
///     |_x: Enclosure<Length>| Ok(Enclosure::point(1.0 * meter / second).unwrap()),
///     initial,
///     IntervalNewtonOptions::default(),
/// );
/// ```
///
/// # Errors
///
/// Returns [`EnclosureError::NaN`], [`EnclosureError::InfinitePoint`], or
/// [`EnclosureError::OutsideDomain`] if `options` contains invalid tolerances or
/// `initial` is unbounded, or propagates any [`EnclosureError`] returned by `f` or `df`.
pub fn interval_newton_all<X, Y, D>(
    f: impl Fn(Enclosure<X>) -> Result<Enclosure<Y>, EnclosureError>,
    df: impl Fn(Enclosure<X>) -> Result<Enclosure<D>, EnclosureError>,
    initial: Enclosure<X>,
    options: IntervalNewtonOptions,
) -> Result<Vec<RootEnclosure<X>>, EnclosureError>
where
    X: EnclosureValue + Coordinate<Scalar = <X as EnclosureValue>::Scalar> + Sub<Output = X>,
    <X as EnclosureValue>::Scalar: RealScalar,
    Y: EnclosureValue<Scalar = <X as EnclosureValue>::Scalar>
        + Coordinate<Scalar = <X as EnclosureValue>::Scalar>
        + Div<D, Output = X>,
    D: EnclosureValue<Scalar = <X as EnclosureValue>::Scalar>,
{
    validate_options(options)?;

    if initial.is_empty() {
        return Ok(Vec::new());
    }

    if !initial.is_bounded() {
        return Err(EnclosureError::InfinitePoint);
    }

    let mut worklist = Vec::new();
    worklist.push(initial);

    let mut subdivisions = 0usize;
    let mut raw_results: Vec<RootEnclosure<X>> = Vec::new();

    'worklist: while let Some(mut current) = worklist.pop() {
        let mut certified_unique = false;
        let mut iterations = 0usize;
        let mut prev_converged = false;
        let mut converged_or_done = false;

        for iter in 0..options.max_iterations {
            iterations = iter + 1;

            let f_x = f(current)?;

            if !f_x.contains_zero() {
                continue 'worklist;
            }

            let mid = current.midpoint().ok_or(EnclosureError::InfinitePoint)?;
            let mid_enc = Enclosure::point(mid)?;
            let f_m = f(mid_enc)?;
            let d_k = df(current)?;

            match f_m.div_split(d_k) {
                Split::Empty => {
                    continue 'worklist;
                }
                Split::One(q) => {
                    let newton_box = mid_enc - q;
                    let next = current.intersection(newton_box);

                    if next.is_empty() {
                        continue 'worklist;
                    }

                    if !certified_unique && certify_unique_step(current, newton_box, f_m, d_k) {
                        certified_unique = true;
                    }

                    let old_width = width_and_scale_si(current).map_or(0.0, |(w, _)| w);
                    let new_width = width_and_scale_si(next).map_or(0.0, |(w, _)| w);
                    let stalled = next == current;
                    let converged = is_converged(next, options);

                    current = next;

                    if converged {
                        if certified_unique
                            || prev_converged
                            || enclosure_contains_zero(d_k)
                            || stalled
                        {
                            converged_or_done = true;
                            break;
                        }

                        prev_converged = true;
                        continue;
                    }

                    let sluggish = !certified_unique
                        && enclosure_contains_zero(d_k)
                        && new_width > 0.5 * old_width;

                    if stalled || sluggish {
                        if subdivisions < options.max_subdivisions
                            && let Some((left, right)) = strict_bisect(current)
                        {
                            subdivisions += 1;
                            worklist.push(right);
                            worklist.push(left);
                            continue 'worklist;
                        }

                        if stalled {
                            converged_or_done = true;
                            break;
                        }
                    }
                }
                Split::Two(q1, q2) => {
                    let x1 = current.intersection(mid_enc - q1);
                    let x2 = current.intersection(mid_enc - q2);

                    let keep1 = !x1.is_empty() && f(x1)?.contains_zero();
                    let keep2 = !x2.is_empty() && f(x2)?.contains_zero();

                    match (keep1, keep2) {
                        (false, false) => {
                            continue 'worklist;
                        }
                        (true, false) => {
                            let stalled = x1 == current;
                            current = x1;

                            if stalled || is_converged(current, options) {
                                if !is_converged(current, options)
                                    && subdivisions < options.max_subdivisions
                                    && let Some((left, right)) = strict_bisect(current)
                                {
                                    subdivisions += 1;
                                    worklist.push(right);
                                    worklist.push(left);
                                    continue 'worklist;
                                }

                                converged_or_done = true;
                                break;
                            }
                        }
                        (false, true) => {
                            let stalled = x2 == current;
                            current = x2;

                            if stalled || is_converged(current, options) {
                                if !is_converged(current, options)
                                    && subdivisions < options.max_subdivisions
                                    && let Some((left, right)) = strict_bisect(current)
                                {
                                    subdivisions += 1;
                                    worklist.push(right);
                                    worklist.push(left);
                                    continue 'worklist;
                                }

                                converged_or_done = true;
                                break;
                            }
                        }
                        (true, true) => {
                            let (first, second) = order_pair(x1, x2);

                            if subdivisions < options.max_subdivisions {
                                subdivisions += 1;
                                worklist.push(second);
                                worklist.push(first);
                                continue 'worklist;
                            }

                            raw_results.push(RootEnclosure {
                                enclosure: first,
                                certification: RootCertification::Possible,
                                iterations,
                            });
                            raw_results.push(RootEnclosure {
                                enclosure: second,
                                certification: RootCertification::Possible,
                                iterations,
                            });
                            continue 'worklist;
                        }
                    }
                }
            }
        }

        if !certified_unique && !f(current)?.contains_zero() {
            continue 'worklist;
        }

        if !certified_unique
            && !converged_or_done
            && options.max_iterations > 0
            && !is_converged(current, options)
            && subdivisions < options.max_subdivisions
            && let Some((left, right)) = strict_bisect(current)
        {
            subdivisions += 1;
            worklist.push(right);
            worklist.push(left);
            continue 'worklist;
        }

        raw_results.push(RootEnclosure {
            enclosure: current,
            certification: if certified_unique {
                RootCertification::Unique
            } else {
                RootCertification::Possible
            },
            iterations,
        });
    }

    sort_roots(&mut raw_results);

    // Merge overlapping or boundary-touching root enclosures.
    let mut merged: Vec<RootEnclosure<X>> = Vec::with_capacity(raw_results.len());

    for item in raw_results {
        if let Some(prev) = merged.last_mut()
            && prev.enclosure.overlaps(item.enclosure)
        {
            let hull = prev.enclosure.hull(item.enclosure);
            let total_iters = prev.iterations.saturating_add(item.iterations);

            if prev.certification == RootCertification::Unique
                && item.certification == RootCertification::Unique
            {
                let d_hull = df(hull)?;

                if !enclosure_contains_zero(d_hull) {
                    prev.enclosure = prev.enclosure.intersection(item.enclosure);
                    prev.iterations = total_iters;
                    continue;
                }
            } else {
                prev.enclosure = hull;
                prev.certification = RootCertification::Possible;
                prev.iterations = total_iters;
                continue;
            }
        }

        merged.push(item);
    }

    // Re-certify Possible enclosures (healing simple roots that fell on a bisection midpoint).
    let mut verified: Vec<RootEnclosure<X>> = Vec::with_capacity(merged.len());

    for idx in 0..merged.len() {
        let entry = merged[idx];

        if entry.certification != RootCertification::Possible {
            verified.push(entry);
            continue;
        }

        let refined = interval_newton(&f, &df, entry.enclosure, options)?;

        match refined.certification {
            RootCertification::Empty => continue,
            RootCertification::Unique => {
                verified.push(RootEnclosure {
                    enclosure: refined.enclosure,
                    certification: RootCertification::Unique,
                    iterations: entry.iterations.saturating_add(refined.iterations),
                });
                continue;
            }
            RootCertification::Possible => {}
        }

        // If the Possible enclosure is very narrow (for example a point root on a
        // bisection boundary), probe an isolated neighborhood to certify uniqueness.
        if let Some(cert) = try_certify_probe(&f, &df, &merged, idx, refined, initial, options) {
            verified.push(cert);
        } else {
            verified.push(RootEnclosure {
                enclosure: refined.enclosure,
                certification: RootCertification::Possible,
                iterations: entry.iterations.saturating_add(refined.iterations),
            });
        }
    }

    sort_roots(&mut verified);

    Ok(verified)
}

fn sort_roots<X: EnclosureValue>(roots: &mut [RootEnclosure<X>]) {
    roots.sort_by(|a, b| {
        let (a_lo, a_hi) = a
            .enclosure
            .inner
            .endpoints()
            .expect("nonempty root enclosure");
        let (b_lo, b_hi) = b
            .enclosure
            .inner
            .endpoints()
            .expect("nonempty root enclosure");

        a_lo.partial_cmp(&b_lo)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a_hi.partial_cmp(&b_hi).unwrap_or(Ordering::Equal))
    });
}
