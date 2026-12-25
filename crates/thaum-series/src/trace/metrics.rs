//! Waveform timing and transient characterization metrics on [`Trace`].

use alloc::vec::Vec;

use super::Trace;
use broomstick_core::Arithmetic;
use thaum::{Coordinate, RealScalar, SampleValue, Slope};

/// Edge polarity for threshold crossing and transition measurements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeDirection {
    /// Crossing with positive slope (`y` moving from below to above the threshold).
    Rising,
    /// Crossing with negative slope (`y` moving from above to below the threshold).
    Falling,
    /// Crossing in either direction.
    Either,
}

fn interpolate_crossing(x0: f64, x1: f64, a: f64, b: f64, target: f64) -> f64 {
    let h = x1 - x0;
    let t = (target - a) / (b - a);
    let x = if t <= 0.5 {
        Arithmetic::mul_add(t, h, x0)
    } else {
        let s = (b - target) / (b - a);
        Arithmetic::mul_add(-s, h, x1)
    };
    x.clamp(x0, x1)
}

fn raw_crossings<X: SampleValue, Y: SampleValue, A: AsRef<[X]>, B: AsRef<[Y]>>(
    trace: &Trace<X, Y, A, B>,
    target: f64,
    direction: EdgeDirection,
) -> Vec<f64> {
    if !target.is_finite() {
        return Vec::new();
    }
    let xs = trace.axis();
    let ys = trace.values();
    let mut out = Vec::new();
    let mut last: Option<f64> = None;

    let mut push = |x: f64| {
        if last != Some(x) {
            last = Some(x);
            out.push(x);
        }
    };

    for i in 0..xs.len() - 1 {
        let x0 = xs[i].sample_value();
        let x1 = xs[i + 1].sample_value();
        let a = ys[i].sample_value();
        let b = ys[i + 1].sample_value();
        let rising = a < b;
        let falling = a > b;

        let dir_ok = match direction {
            EdgeDirection::Rising => rising,
            EdgeDirection::Falling => falling,
            EdgeDirection::Either => a != b || a == target,
        };
        if !dir_ok {
            continue;
        }

        let hit_start = a == target
            && match direction {
                EdgeDirection::Either => true,
                EdgeDirection::Rising => b >= a,
                EdgeDirection::Falling => b < a,
            };
        if hit_start {
            push(x0);
        } else if (a < target && b > target) || (a > target && b < target) {
            push(interpolate_crossing(x0, x1, a, b, target));
        } else if b == target && a != target {
            push(x1);
        }
    }
    out
}

fn step_from_native_delta<X: SampleValue>(delta_native: f64) -> Option<X::StepQuantity> {
    let si = X::step_scale().apply(delta_native);
    let narrowed = X::Precision::from_f64(si);
    if !si.is_finite() || !narrowed.to_f64().is_finite() {
        return None;
    }
    Some(X::StepQuantity::from_si(narrowed))
}

impl<X: SampleValue, Y: SampleValue, A: AsRef<[X]>, B: AsRef<[Y]>> Trace<X, Y, A, B> {
    /// Return all ascending coordinates where the trace crosses `level` in the requested
    /// [`EdgeDirection`].
    #[must_use]
    pub fn threshold_crossings(&self, level: Y, direction: EdgeDirection) -> Vec<X> {
        raw_crossings(self, level.sample_value(), direction)
            .into_iter()
            .filter_map(X::try_from_sample)
            .collect()
    }

    /// Return the first coordinate where the trace crosses `level` in the requested
    /// [`EdgeDirection`].
    #[must_use]
    pub fn first_threshold_crossing(&self, level: Y, direction: EdgeDirection) -> Option<X> {
        raw_crossings(self, level.sample_value(), direction)
            .into_iter()
            .next()
            .and_then(X::try_from_sample)
    }

    /// Transition duration between explicit `low` and `high` thresholds (for
    /// [`EdgeDirection::Rising`]: time from first rising crossing of `low` to the first
    /// subsequent rising crossing of `high`; for [`EdgeDirection::Falling`]: time from
    /// first falling crossing of `high` to the first subsequent falling crossing of `low`).
    #[must_use]
    pub fn transition_time(
        &self,
        low: Y,
        high: Y,
        direction: EdgeDirection,
    ) -> Option<X::StepQuantity> {
        let lo = low.sample_value();
        let hi = high.sample_value();
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return None;
        }
        let (first_level, second_level, dir) = match direction {
            EdgeDirection::Rising => (lo, hi, EdgeDirection::Rising),
            EdgeDirection::Falling => (hi, lo, EdgeDirection::Falling),
            EdgeDirection::Either => {
                return self
                    .transition_time(low, high, EdgeDirection::Rising)
                    .or_else(|| self.transition_time(low, high, EdgeDirection::Falling));
            }
        };

        let first_crossings = raw_crossings(self, first_level, dir);
        let second_crossings = raw_crossings(self, second_level, dir);
        for &t1 in &first_crossings {
            if let Some(&t2) = second_crossings.iter().find(|&&t| t >= t1) {
                return step_from_native_delta::<X>(t2 - t1);
            }
        }
        None
    }

    /// Rising transition duration between fractional excursion thresholds
    /// `y_min + low_frac * (y_max - y_min)` and `y_min + high_frac * (y_max - y_min)`
    /// (commonly `0.1, 0.9` or `0.2, 0.8`).
    #[must_use]
    pub fn rise_time(&self, low_frac: f64, high_frac: f64) -> Option<X::StepQuantity> {
        if !(0.0..1.0).contains(&low_frac)
            || !(0.0..=1.0).contains(&high_frac)
            || low_frac >= high_frac
        {
            return None;
        }
        let (lo_y, hi_y) = self.min_max();
        let a = lo_y.sample_value();
        let b = hi_y.sample_value();
        if a >= b {
            return None;
        }
        let low = Y::try_from_sample(a + low_frac * (b - a))?;
        let high = Y::try_from_sample(a + high_frac * (b - a))?;
        self.transition_time(low, high, EdgeDirection::Rising)
    }

    /// Falling transition duration between `high_frac` and `low_frac` of the trace's
    /// peak-to-peak excursion (commonly `0.9, 0.1` or `0.8, 0.2`).
    #[must_use]
    pub fn fall_time(&self, high_frac: f64, low_frac: f64) -> Option<X::StepQuantity> {
        if !(0.0..1.0).contains(&low_frac)
            || !(0.0..=1.0).contains(&high_frac)
            || low_frac >= high_frac
        {
            return None;
        }
        let (lo_y, hi_y) = self.min_max();
        let a = lo_y.sample_value();
        let b = hi_y.sample_value();
        if a >= b {
            return None;
        }
        let low = Y::try_from_sample(a + low_frac * (b - a))?;
        let high = Y::try_from_sample(a + high_frac * (b - a))?;
        self.transition_time(low, high, EdgeDirection::Falling)
    }

    /// Average slew rate `(high - low) / dt` (signed negative for falling transitions)
    /// across the transition between `low` and `high`.
    #[must_use]
    pub fn slew_rate(&self, low: Y, high: Y, direction: EdgeDirection) -> Option<Slope<X, Y>> {
        let dt = self.transition_time(low, high, direction)?;
        let dt_si = dt.into_si().to_f64();
        if dt_si <= 0.0 || !dt_si.is_finite() {
            return None;
        }
        let dy_native = match direction {
            EdgeDirection::Falling => low.sample_value() - high.sample_value(),
            EdgeDirection::Rising | EdgeDirection::Either => {
                high.sample_value() - low.sample_value()
            }
        };
        let dy_si = Y::step_scale().apply(dy_native);
        Slope::try_from_si(dy_si / dt_si).ok()
    }

    /// Signed propagation delay `x_other - x_self` from this trace's first matching crossing
    /// of `self_level` to `other`'s first matching crossing of `other_level`.
    #[must_use]
    pub fn propagation_delay<Z, C, D>(
        &self,
        other: &Trace<X, Z, C, D>,
        self_level: Y,
        other_level: Z,
        self_dir: EdgeDirection,
        other_dir: EdgeDirection,
    ) -> Option<X::StepQuantity>
    where
        Z: SampleValue,
        C: AsRef<[X]>,
        D: AsRef<[Z]>,
    {
        let t_self = raw_crossings(self, self_level.sample_value(), self_dir)
            .into_iter()
            .next()?;
        let t_other = raw_crossings(other, other_level.sample_value(), other_dir)
            .into_iter()
            .next()?;
        step_from_native_delta::<X>(t_other - t_self)
    }

    /// Settling duration from the start of the trace until the waveform enters and remains
    /// permanently inside `|y(x) - target| <= band`. Returns `None` if the final sample lies
    /// outside the settling band.
    #[must_use]
    pub fn settling_time(&self, target: Y, band: Y::StepQuantity) -> Option<X::StepQuantity> {
        let target_native = target.sample_value();
        let band_si = band.into_si().to_f64();
        if !target_native.is_finite() || !band_si.is_finite() || band_si < 0.0 {
            return None;
        }
        let band_native = Y::step_scale().inverse().apply(band_si);
        if !band_native.is_finite() {
            return None;
        }
        let lo = target_native - band_native;
        let hi = target_native + band_native;

        let xs = self.axis();
        let ys = self.values();
        let last_y = ys[ys.len() - 1].sample_value();
        if last_y < lo || last_y > hi {
            return None;
        }

        // Scan backwards for the last point outside [lo, hi]; the settling instant is the
        // exact linear crossing of the violated boundary on the immediately following segment.
        for i in (0..ys.len() - 1).rev() {
            let y_out = ys[i].sample_value();
            if y_out < lo || y_out > hi {
                let x0 = xs[i].sample_value();
                let x1 = xs[i + 1].sample_value();
                let y_in = ys[i + 1].sample_value();
                let boundary = if y_out > hi { hi } else { lo };
                let x_settle = interpolate_crossing(x0, x1, y_out, y_in, boundary);
                return step_from_native_delta::<X>(x_settle - xs[0].sample_value());
            }
        }
        // Already within the band for the entire trace.
        step_from_native_delta::<X>(0.0)
    }
}
