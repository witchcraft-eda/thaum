//! Modified Akima (`makima`) piecewise cubic Hermite interpolation backend.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::ControlFlow;

use broomstick_core::poly::{cubic_roots, quadratic_roots};
use broomstick_core::{Arithmetic, Float, Magnitude};
use broomstick_interpolation::{Boundary, Error, Samples, Segment, hermite};

#[inline]
fn finite(value: f64) -> Result<f64, Error> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::NonFinite)
    }
}

#[inline]
fn secant(a: f64, b: f64, h: f64) -> f64 {
    let delta = b - a;

    if delta.is_finite() {
        delta / h
    } else {
        b / h - a / h
    }
}

#[inline]
fn rem_euclid_positive(x: f64, span: f64) -> f64 {
    let r = x % span;

    if r < 0.0 { r + span } else { r }
}

/// Owned raw `f64` 1D curve samples used internally by logarithmic and complex curves.
#[derive(Clone, Debug)]
pub(crate) struct OwnedRawCurveData {
    pub(crate) knots: Vec<f64>,
    pub(crate) values: Vec<f64>,
    pub(crate) boundary: Boundary,
}

impl Samples<1> for OwnedRawCurveData {
    fn count(&self, _: usize) -> usize {
        self.knots.len()
    }

    fn boundary(&self, _: usize) -> Boundary {
        self.boundary
    }

    fn knot(&self, _: usize, index: usize) -> f64 {
        self.knots[index]
    }

    fn sample_count(&self) -> usize {
        self.values.len()
    }

    fn value(&self, index: usize) -> f64 {
        self.values[index]
    }
}

/// Validate raw knot coordinates on axis 0.
pub(crate) fn validate_raw_knots(knots: &[f64]) -> Result<(), Error> {
    let count = knots.len();

    if count < 2 {
        return Err(Error::TooFewKnots { axis: 0, count });
    }

    let first = knots[0];

    if !first.is_finite() {
        return Err(Error::NonFiniteKnot { axis: 0, index: 0 });
    }

    let mut previous = first;

    for (index, &current) in knots.iter().enumerate().skip(1) {
        if !current.is_finite() {
            return Err(Error::NonFiniteKnot { axis: 0, index });
        }

        if current <= previous {
            return Err(Error::NonIncreasing { axis: 0, index });
        }

        previous = current;
    }

    if !(previous - first).is_finite() {
        return Err(Error::AxisTooWide { axis: 0 });
    }

    Ok(())
}

/// Validate 1D knots, values, and periodic seam invariants identically to
/// `broomstick_interpolation::Curve::from_data`.
pub(crate) fn validate_1d(data: &impl Samples<1>) -> Result<(), Error> {
    let count = data.count(0);

    if count < 2 {
        return Err(Error::TooFewKnots { axis: 0, count });
    }

    let first = data.knot(0, 0);

    if !first.is_finite() {
        return Err(Error::NonFiniteKnot { axis: 0, index: 0 });
    }

    let mut previous = first;

    for index in 1..count {
        let current = data.knot(0, index);

        if !current.is_finite() {
            return Err(Error::NonFiniteKnot { axis: 0, index });
        }

        if current <= previous {
            return Err(Error::NonIncreasing { axis: 0, index });
        }

        previous = current;
    }

    if !(previous - first).is_finite() {
        return Err(Error::AxisTooWide { axis: 0 });
    }

    let actual = data.sample_count();

    if actual != count {
        return Err(Error::SampleCount {
            expected: count,
            actual,
        });
    }

    if let Some(index) = (0..actual).find(|&i| !data.value(i).is_finite()) {
        return Err(Error::NonFiniteSample { index });
    }

    if data.boundary(0) == Boundary::Periodic && data.value(0) != data.value(count - 1) {
        return Err(Error::OpenSeam {
            axis: 0,
            first: 0,
            last: count - 1,
        });
    }

    Ok(())
}

/// Compute Modified Akima (`makima`) knot slopes for `n >= 2` validated knots.
fn makima_slopes_1d(data: &impl Samples<1>) -> Result<Vec<f64>, Error> {
    let n = data.count(0);
    let m_len = n - 1;
    let periodic = data.boundary(0) == Boundary::Periodic;

    let mut delta = Vec::with_capacity(m_len + 4);
    delta.push(0.0);
    delta.push(0.0);

    for i in 0..m_len {
        let h = data.knot(0, i + 1) - data.knot(0, i);
        let s = secant(data.value(i), data.value(i + 1), h);

        if !s.is_finite() {
            return Err(Error::NonFinite);
        }

        delta.push(s);
    }

    if n == 2 {
        return Ok(vec![delta[2]; 2]);
    }

    if periodic {
        // Wrap secants cyclically so d_0 == d_{n-1} gives periodic C^1 continuity.
        let d_last = delta[m_len + 1];
        let d_prev = delta[m_len];
        let d_first = delta[2];
        let d_second = delta[3];

        delta[1] = d_last;
        delta[0] = d_prev;
        delta.push(d_first);
        delta.push(d_second);
    } else {
        // Akima linear boundary secant extensions:
        // m_{-1} = 2*m_0 - m_1, m_{-2} = 2*m_{-1} - m_0
        let d0 = delta[2];
        let d1 = delta[3];
        let dm1 = 2.0 * d0 - d1;
        let dm2 = 2.0 * dm1 - d0;

        delta[1] = dm1;
        delta[0] = dm2;

        // m_{n-1} = 2*m_{n-2} - m_{n-3}, m_n = 2*m_{n-1} - m_{n-2}
        let dn_1 = delta[m_len + 1];
        let dn_2 = delta[m_len];
        let dp1 = 2.0 * dn_1 - dn_2;
        let dp2 = 2.0 * dp1 - dn_1;

        delta.push(dp1);
        delta.push(dp2);
    }

    let mut tangents = Vec::with_capacity(n);

    for i in 0..n {
        let d_m2 = delta[i];
        let d_m1 = delta[i + 1];
        let d_0 = delta[i + 2];
        let d_p1 = delta[i + 3];

        let mut w1 = Magnitude::abs(d_p1 - d_0) + 0.5 * Magnitude::abs(d_p1 + d_0);
        let mut w2 = Magnitude::abs(d_m1 - d_m2) + 0.5 * Magnitude::abs(d_m1 + d_m2);

        if (!w1.is_finite() || !w2.is_finite())
            && d_m2.is_finite()
            && d_m1.is_finite()
            && d_0.is_finite()
            && d_p1.is_finite()
        {
            let s = 0.25;

            w1 = Magnitude::abs(d_p1 * s - d_0 * s) + 0.5 * Magnitude::abs(d_p1 * s + d_0 * s);
            w2 = Magnitude::abs(d_m1 * s - d_m2 * s) + 0.5 * Magnitude::abs(d_m1 * s + d_m2 * s);
        }

        let w_max = Float::max(w1, w2);

        let slope = if w_max == 0.0 {
            Float::midpoint(d_m1, d_0)
        } else if !w_max.is_finite() {
            return Err(Error::NonFinite);
        } else {
            let nw1 = w1 / w_max;
            let nw2 = w2 / w_max;

            (nw1 * d_m1 + nw2 * d_0) / (nw1 + nw2)
        };

        if !slope.is_finite() {
            return Err(Error::NonFinite);
        }

        tangents.push(slope);
    }

    if periodic {
        tangents[n - 1] = tangents[0];
    }

    Ok(tangents)
}

#[derive(Clone, Copy)]
struct Extension {
    x: f64,
    endpoint: f64,
}

impl Extension {
    fn evaluate(self, value: f64, slope: f64) -> f64 {
        let offset = self.x - self.endpoint;

        if offset.is_finite() {
            Arithmetic::mul_add(offset, slope, value)
        } else {
            Arithmetic::mul_add(
                self.x,
                slope,
                Arithmetic::mul_add(-self.endpoint, slope, value),
            )
        }
    }
}

#[derive(Clone, Copy)]
struct Cell {
    i: usize,
    h: f64,
    clamped: bool,
    t: f64,
    from_right: bool,
    extension: Option<Extension>,
}

impl Cell {
    fn interior(i: usize, start: f64, end: f64, x: f64) -> Self {
        let h = end - start;
        let left = x - start;
        let right = end - x;

        Self {
            i,
            h,
            clamped: false,
            t: Float::min(left, right) / h,
            from_right: right < left,
            extension: None,
        }
    }

    fn cubic(self, a: f64, b: f64, m: f64, k: f64) -> (f64, f64) {
        if let Some(extension) = self.extension {
            let (value, slope) = if self.from_right { (b, k) } else { (a, m) };
            return (extension.evaluate(value, slope), slope);
        }

        let (value, slope) = if self.from_right {
            let (v, s) = hermite(self.t, self.h, b, a, -k, -m);
            (v, -s)
        } else {
            hermite(self.t, self.h, a, b, m, k)
        };

        (value, if self.clamped { 0.0 } else { slope })
    }
}

fn locate(data: &impl Samples<1>, x: f64, hint: &mut usize) -> Result<Cell, Error> {
    if !x.is_finite() {
        return Err(Error::NonFinite);
    }

    let last = data.count(0) - 1;
    let i = *hint;

    if i < last {
        let start = data.knot(0, i);
        let end = data.knot(0, i + 1);

        if x >= start && x < end {
            return Ok(Cell::interior(i, start, end, x));
        }

        if x >= end && i + 1 < last {
            let next = data.knot(0, i + 2);

            if x < next {
                *hint = i + 1;
                return Ok(Cell::interior(i + 1, end, next, x));
            }
        } else if x < start && i > 0 {
            let prev = data.knot(0, i - 1);

            if x >= prev {
                *hint = i - 1;
                return Ok(Cell::interior(i - 1, prev, start, x));
            }
        }
    }

    let cell = find_cell(data, x, last)?;
    *hint = cell.i;

    Ok(cell)
}

fn find_cell(data: &impl Samples<1>, mut x: f64, last: usize) -> Result<Cell, Error> {
    let boundary = data.boundary(0);
    let lo = data.knot(0, 0);
    let hi = data.knot(0, last);
    let mut clamped = false;
    let mut extension = None;

    if x < lo || x > hi || (x == hi && boundary == Boundary::Periodic) {
        match boundary {
            Boundary::Reject => return Err(Error::Outside),
            Boundary::Clamp => {
                x = Float::clamp(x, lo, hi);
                clamped = true;
            }
            Boundary::Linear => {
                let endpoint = Float::clamp(x, lo, hi);
                extension = Some(Extension { x, endpoint });
                x = endpoint;
            }
            Boundary::Periodic => {
                let span = hi - lo;

                x = if x == hi {
                    lo
                } else {
                    let phase = rem_euclid_positive(x, span) - rem_euclid_positive(lo, span);
                    lo + rem_euclid_positive(phase, span)
                };

                if !x.is_finite() {
                    return Err(Error::NonFinite);
                }

                if x >= hi {
                    x = lo;
                }
            }
        }
    }

    let mut left = 0;
    let mut count = last;

    while count > 1 {
        let half = count / 2;
        let mid = left + half;

        if data.knot(0, mid) <= x {
            left = mid;
        }

        count -= half;
    }

    Ok(Cell {
        clamped,
        extension,
        ..Cell::interior(left, data.knot(0, left), data.knot(0, left + 1), x)
    })
}

#[inline]
fn map_unit_to_segment(x0: f64, x1: f64, h: f64, t: f64) -> f64 {
    let x = if t <= 0.5 {
        Arithmetic::mul_add(t, h, x0)
    } else {
        Arithmetic::mul_add(-(1.0 - t), h, x1)
    };

    Float::clamp(x, x0, x1)
}

/// Validated Modified Akima (`makima`) 1D cubic Hermite curve over sample source `D`.
#[derive(Clone, Debug)]
pub(crate) struct MakimaCurve<D> {
    data: D,
    tangents: Vec<f64>,
}

impl<D: Samples<1>> MakimaCurve<D> {
    pub(crate) fn from_data(data: D) -> Result<Self, Error> {
        validate_1d(&data)?;
        let tangents = makima_slopes_1d(&data)?;

        Ok(Self { data, tangents })
    }

    #[inline]
    pub(crate) fn data(&self) -> &D {
        &self.data
    }

    #[inline]
    pub(crate) fn domain(&self) -> (f64, f64) {
        (
            self.data.knot(0, 0),
            self.data.knot(0, self.data.count(0) - 1),
        )
    }

    #[inline]
    pub(crate) fn sample_with_hint(&self, x: f64, hint: &mut usize) -> Result<f64, Error> {
        let cell = locate(&self.data, x, hint)?;
        let i = cell.i;
        let (value, _) = cell.cubic(
            self.data.value(i),
            self.data.value(i + 1),
            self.tangents[i],
            self.tangents[i + 1],
        );

        finite(value)
    }

    #[inline]
    pub(crate) fn sample_with_slope_and_hint(
        &self,
        x: f64,
        hint: &mut usize,
    ) -> Result<(f64, f64), Error> {
        let cell = locate(&self.data, x, hint)?;
        let i = cell.i;
        let (value, slope) = cell.cubic(
            self.data.value(i),
            self.data.value(i + 1),
            self.tangents[i],
            self.tangents[i + 1],
        );

        Ok((finite(value)?, finite(slope)?))
    }

    pub(crate) fn crossings(&self, target: f64) -> Vec<f64> {
        let mut out = Vec::new();

        let _ = self.for_each_crossing(target, |x| {
            out.push(x);
            ControlFlow::Continue(())
        });

        out
    }

    pub(crate) fn first_crossing(&self, target: f64) -> Option<f64> {
        let mut found = None;

        let _ = self.for_each_crossing(target, |x| {
            found = Some(x);
            ControlFlow::Break(())
        });

        found
    }

    fn for_each_crossing(
        &self,
        target: f64,
        mut emit: impl FnMut(f64) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        if !target.is_finite() {
            return ControlFlow::Continue(());
        }

        let n = self.data.count(0);
        let mut last_emitted: Option<f64> = None;

        let mut push_unique = |x: f64| -> ControlFlow<()> {
            if last_emitted == Some(x) {
                return ControlFlow::Continue(());
            }

            last_emitted = Some(x);
            emit(x)
        };

        for i in 0..n - 1 {
            let x0 = self.data.knot(0, i);
            let x1 = self.data.knot(0, i + 1);
            let h = x1 - x0;
            let a = self.data.value(i);
            let b = self.data.value(i + 1);
            let m = self.tangents[i];
            let k = self.tangents[i + 1];

            if a == target {
                push_unique(x0)?;
            }

            // Expand Hermite(t) - target = c3*t^3 + c2*t^2 + c1*t + c0 on t in [0, 1].
            let hm = h * m;
            let hk = h * k;
            let c0 = a - target;
            let c1 = hm;
            let c2 = 3.0 * (b - a) - (2.0 * hm + hk);
            let c3 = 2.0 * (a - b) + (hm + hk);

            if a == target && b == target {
                if c3 != 0.0 {
                    let t = -(c3 + c2) / c3;

                    if t > 0.0 && t < 1.0 {
                        push_unique(map_unit_to_segment(x0, x1, h, t))?;
                    }
                }
            } else if a == target {
                for t in quadratic_roots(c3, c2, c1) {
                    if t > 0.0 && t < 1.0 {
                        push_unique(map_unit_to_segment(x0, x1, h, t))?;
                    }
                }
            } else if b == target {
                for t in quadratic_roots(c3, c3 + c2, -c0) {
                    if t > 0.0 && t < 1.0 {
                        push_unique(map_unit_to_segment(x0, x1, h, t))?;
                    }
                }
            } else {
                for t in cubic_roots(c3, c2, c1, c0) {
                    if t > 0.0 && t < 1.0 {
                        push_unique(map_unit_to_segment(x0, x1, h, t))?;
                    }
                }
            }

            if b == target {
                push_unique(x1)?;
            }
        }

        ControlFlow::Continue(())
    }

    pub(crate) fn segments(&self) -> impl Iterator<Item = Segment> + '_ {
        (0..self.data.count(0) - 1).map(|i| Segment {
            width: self.data.knot(0, i + 1) - self.data.knot(0, i),
            values: [self.data.value(i), self.data.value(i + 1)],
            slopes: Some([self.tangents[i], self.tangents[i + 1]]),
        })
    }
}
