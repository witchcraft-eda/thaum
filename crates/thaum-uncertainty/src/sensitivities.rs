//! Sparse, sorted SI partial derivatives.

use super::SourceId;

/// Compact sorted `(SourceId, f64)` partial-derivative storage in canonical SI units.
///
/// Zero-source constants and single-source measurements stay completely stack-resident
/// (32 bytes total); multi-source expressions spill transparently to a sorted heap vector.
#[derive(Clone, Debug)]
pub(crate) enum Sensitivities {
    Empty,
    Single([(SourceId, f64); 1]),
    Heap(Vec<(SourceId, f64)>),
}

impl Sensitivities {
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self::Empty
    }

    #[inline]
    pub(crate) const fn single(id: SourceId, coeff: f64) -> Self {
        if coeff == 0.0 {
            return Self::Empty;
        }
        Self::Single([(id, coeff)])
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[(SourceId, f64)] {
        match self {
            Self::Empty => &[],
            Self::Single(entry) => entry.as_slice(),
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    fn from_sorted_vec(vec: Vec<(SourceId, f64)>) -> Self {
        match vec.len() {
            0 => Self::Empty,
            1 => Self::Single([vec[0]]),
            _ => Self::Heap(vec),
        }
    }

    /// Sort and coalesce arbitrary `(SourceId, f64)` pairs in `O(M log M)` time,
    /// using compensated summation for finite entries with matching `SourceId` and
    /// pruning exact zero cancellations.
    pub(crate) fn from_unsorted_pairs(mut pairs: Vec<(SourceId, f64)>) -> Self {
        if pairs.is_empty() {
            return Self::Empty;
        }
        if pairs.len() == 1 {
            let (id, coeff) = pairs[0];
            return Self::single(id, coeff);
        }
        pairs.sort_unstable_by_key(|&(id, _)| id);

        let mut out: Vec<(SourceId, f64)> = Vec::new();
        let mut i = 0;
        while i < pairs.len() {
            let id = pairs[i].0;
            let mut j = i + 1;
            while j < pairs.len() && pairs[j].0 == id {
                j += 1;
            }
            let total = if j == i + 1 {
                pairs[i].1
            } else if pairs[i..j].iter().all(|&(_, v)| v.is_finite()) {
                let mut acc = thaum::Accumulator::<f64>::new();
                for &(_, v) in &pairs[i..j] {
                    acc.add(v);
                }
                acc.total()
            } else {
                pairs[i..j].iter().fold(0.0_f64, |acc, &(_, v)| acc + v)
            };
            if total != 0.0 {
                out.push((id, total));
            }
            i = j;
        }
        Self::from_sorted_vec(out)
    }

    /// Apply a derivative rule once per source. Missing derivatives are
    /// zero. Keep non-finite results and prune only exact cancellations.
    pub(super) fn combine(&self, other: &Self, mut rule: impl FnMut(f64, f64) -> f64) -> Self {
        let mut a = self.as_slice();
        let mut b = other.as_slice();
        let capacity = a.len().max(b.len());
        let mut result = Self::Empty;
        while !a.is_empty() || !b.is_empty() {
            let (id, ca, cb) = if b.is_empty() || (!a.is_empty() && a[0].0 < b[0].0) {
                let (id, ca) = a[0];
                a = &a[1..];
                (id, ca, 0.0)
            } else if a.is_empty() || b[0].0 < a[0].0 {
                let (id, cb) = b[0];
                b = &b[1..];
                (id, 0.0, cb)
            } else {
                let (id, ca) = a[0];
                let cb = b[0].1;
                a = &a[1..];
                b = &b[1..];
                (id, ca, cb)
            };
            let value = rule(ca, cb);
            if value == 0.0 {
                continue;
            }
            match &mut result {
                Self::Empty => result = Self::Single([(id, value)]),
                Self::Single(first) => {
                    let mut vec = Vec::with_capacity(capacity.max(2));
                    vec.push(first[0]);
                    vec.push((id, value));
                    result = Self::Heap(vec);
                }
                Self::Heap(vec) => vec.push((id, value)),
            }
        }
        result
    }

    pub(crate) fn scaled(&self, factor: f64) -> Self {
        if factor == 1.0 {
            self.clone()
        } else {
            self.combine(&Self::Empty, |c, _| c * factor)
        }
    }

    pub(super) fn scale_in_place(&mut self, factor: f64) {
        if factor == 1.0 {
            return;
        }
        match self {
            Self::Empty => {}
            Self::Single(entry) => {
                let value = entry[0].1 * factor;
                if value == 0.0 {
                    *self = Self::Empty;
                } else {
                    entry[0].1 = value;
                }
            }
            Self::Heap(vec) => {
                vec.retain_mut(|(_, c)| {
                    *c *= factor;
                    *c != 0.0
                });
                if vec.len() <= 1 {
                    let taken = std::mem::take(vec);
                    *self = Self::from_sorted_vec(taken);
                }
            }
        }
    }

    pub(super) fn divided(&self, divisor: f64) -> Self {
        self.combine(&Self::Empty, |c, _| c / divisor)
    }

    pub(super) fn div_in_place(&mut self, divisor: f64) {
        if divisor == 1.0 {
            return;
        }
        match self {
            Self::Empty => {}
            Self::Single(entry) => {
                let value = entry[0].1 / divisor;
                if value == 0.0 {
                    *self = Self::Empty;
                } else {
                    entry[0].1 = value;
                }
            }
            Self::Heap(vec) => {
                vec.retain_mut(|(_, c)| {
                    *c /= divisor;
                    *c != 0.0
                });
                if vec.len() <= 1 {
                    let taken = std::mem::take(vec);
                    *self = Self::from_sorted_vec(taken);
                }
            }
        }
    }

    pub(super) fn linear_combination(&self, alpha: f64, other: &Self, beta: f64) -> Self {
        self.combine(other, |a, b| {
            if a == 0.0 {
                beta * b
            } else if b == 0.0 {
                alpha * a
            } else {
                alpha * a + beta * b
            }
        })
    }
}
