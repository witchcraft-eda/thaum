use alloc::vec::Vec;
use core::cell::RefCell;
use core::fmt;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use broomstick_differentiation::{Dual as ScalarDual, ReverseError};
use thaum::{Float, One, Zero};

#[inline]
pub(super) fn dual_recip<F: Float>(u: ScalarDual<F>) -> ScalarDual<F> {
    let inv = F::ONE / u.value;

    if inv.is_normal() {
        return ScalarDual::new(inv, -(u.tangent * inv) * inv);
    }

    u.recip()
}

#[inline]
pub(super) fn dual_div<F: Float>(a: ScalarDual<F>, b: ScalarDual<F>) -> ScalarDual<F> {
    let inv = F::ONE / b.value;

    if inv.is_normal() {
        let value = a.value * inv;
        let tangent = (-value).mul_add(b.tangent * inv, a.tangent * inv);

        return ScalarDual::new(value, tangent);
    }

    a / b
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct DualTapeNode<F> {
    parents: [usize; 2],
    partials: [ScalarDual<F>; 2],
    arity: u8,
}

impl<F: Float> DualTapeNode<F> {
    #[inline]
    const fn empty() -> Self {
        Self {
            parents: [0, 0],
            partials: [ScalarDual::ZERO, ScalarDual::ZERO],
            arity: 0,
        }
    }
}

/// Reusable dual-valued Wengert tape for Forward-over-Reverse second-order AD.
///
/// Recording a scalar model $f: \mathbb{R}^N \to \mathbb{R}$ with inputs seeded
/// as `x_i + v_i ε` and running [`Self::backward_into`] yields both the exact
/// gradient `∇f(x)` (primal adjoints) and exact Hessian-vector product `H(x) v`
/// (tangent adjoints) in a single reverse sweep, enabling exact `N × N` Hessians
/// in `N` passes rather than `N * (N + 1) / 2`.
pub struct DualReverseTape<F> {
    nodes: RefCell<Vec<DualTapeNode<F>>>,
}

impl<F: Float> Default for DualReverseTape<F> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<F: Float> fmt::Debug for DualReverseTape<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DualReverseTape")
            .field("len", &self.len())
            .field("capacity", &self.capacity())
            .finish()
    }
}

impl<F: Float> DualReverseTape<F> {
    /// Construct an empty dual Wengert tape.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: RefCell::new(Vec::new()),
        }
    }

    /// Construct a tape pre-allocated for `capacity` operation nodes so repeated
    /// passes after [`Self::reset`] perform zero tape reallocations.
    #[inline]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            nodes: RefCell::new(Vec::with_capacity(capacity)),
        }
    }

    /// Number of recorded nodes currently on the tape.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.borrow().len()
    }

    /// Whether no nodes are currently recorded on the tape.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.borrow().is_empty()
    }

    /// Allocated node capacity of the tape.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.nodes.borrow().capacity()
    }

    /// Clear all recorded nodes while retaining allocated capacity for reuse.
    #[inline]
    pub fn reset(&self) {
        self.nodes.borrow_mut().clear();
    }

    /// Push a leaf variable seeded with primal `value` and forward tangent `tangent`.
    #[inline]
    pub fn var(&self, value: F, tangent: F) -> DualRevVar<'_, F> {
        self.var_dual(ScalarDual::new(value, tangent))
    }

    /// Push a leaf variable carrying an explicit [`ScalarDual`] seed.
    #[inline]
    pub fn var_dual(&self, dual: ScalarDual<F>) -> DualRevVar<'_, F> {
        let mut nodes = self.nodes.borrow_mut();
        let id = nodes.len();
        nodes.push(DualTapeNode::empty());

        DualRevVar {
            id,
            dual,
            tape: self,
        }
    }

    /// Push a constant leaf with zero forward tangent.
    #[inline]
    pub fn constant(&self, value: F) -> DualRevVar<'_, F> {
        self.var_dual(ScalarDual::constant(value))
    }

    #[inline]
    pub(super) fn push_unary(
        &self,
        parent: usize,
        partial: ScalarDual<F>,
        dual: ScalarDual<F>,
    ) -> DualRevVar<'_, F> {
        let mut nodes = self.nodes.borrow_mut();
        let id = nodes.len();
        nodes.push(DualTapeNode {
            parents: [parent, 0],
            partials: [partial, ScalarDual::ZERO],
            arity: 1,
        });

        DualRevVar {
            id,
            dual,
            tape: self,
        }
    }

    #[inline]
    pub(super) fn push_binary(
        &self,
        p0: usize,
        d0: ScalarDual<F>,
        p1: usize,
        d1: ScalarDual<F>,
        dual: ScalarDual<F>,
    ) -> DualRevVar<'_, F> {
        let mut nodes = self.nodes.borrow_mut();
        let id = nodes.len();
        nodes.push(DualTapeNode {
            parents: [p0, p1],
            partials: [d0, d1],
            arity: 2,
        });

        DualRevVar {
            id,
            dual,
            tape: self,
        }
    }

    /// Run a dual-valued reverse adjoint sweep seeded with `adjoints[output.id()] = 1 + 0ε`.
    ///
    /// Upon success, for every leaf input `i`, `adjoints[i].value` holds the exact
    /// gradient component `∂f / ∂x_i` and `adjoints[i].tangent` holds the exact
    /// Hessian-vector product entry `(H(x) v)_i`.
    ///
    /// # Errors
    ///
    /// Returns [`ReverseError::InvalidVariable`] if `output` does not belong to the
    /// active tape length, or [`ReverseError::LengthMismatch`] if
    /// `adjoints.len() < self.len()`.
    pub fn backward_into(
        &self,
        output: DualRevVar<'_, F>,
        adjoints: &mut [ScalarDual<F>],
    ) -> Result<(), ReverseError> {
        let nodes = self.nodes.borrow();
        let len = nodes.len();

        if output.id >= len {
            return Err(ReverseError::InvalidVariable { id: output.id, len });
        }

        if adjoints.len() < len {
            return Err(ReverseError::LengthMismatch {
                expected: len,
                actual: adjoints.len(),
            });
        }

        for slot in &mut adjoints[..len] {
            *slot = ScalarDual::ZERO;
        }

        adjoints[output.id] = ScalarDual::ONE;

        for i in (0..=output.id).rev() {
            let adj = adjoints[i];

            if adj.value == F::ZERO && adj.tangent == F::ZERO {
                continue;
            }

            let node = nodes[i];

            if node.arity >= 1 {
                let p = node.partials[0];
                let dst = &mut adjoints[node.parents[0]];
                dst.value = adj.value.mul_add(p.value, dst.value);
                dst.tangent = adj
                    .tangent
                    .mul_add(p.value, adj.value.mul_add(p.tangent, dst.tangent));
            }

            if node.arity == 2 {
                let p = node.partials[1];
                let dst = &mut adjoints[node.parents[1]];
                dst.value = adj.value.mul_add(p.value, dst.value);
                dst.tangent = adj
                    .tangent
                    .mul_add(p.value, adj.value.mul_add(p.tangent, dst.tangent));
            }
        }

        Ok(())
    }
}

/// Active Forward-over-Reverse variable recorded on a [`DualReverseTape`].
///
/// Lightweight (`Copy`), supporting standard arithmetic operators and smooth
/// elementary functions for `O(N)` Hessians and single-pass Hessian-vector products.
#[must_use]
pub struct DualRevVar<'t, F> {
    pub(super) id: usize,
    pub(super) dual: ScalarDual<F>,
    pub(super) tape: &'t DualReverseTape<F>,
}

impl<F: Copy> Copy for DualRevVar<'_, F> {}

impl<F: Copy> Clone for DualRevVar<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: fmt::Debug> fmt::Debug for DualRevVar<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DualRevVar")
            .field("id", &self.id)
            .field("dual", &self.dual)
            .finish()
    }
}

impl<'t, F: Float> DualRevVar<'t, F> {
    /// Node index on the owning [`DualReverseTape`].
    #[inline]
    #[must_use]
    pub const fn id(self) -> usize {
        self.id
    }

    /// Underlying first-order [`ScalarDual`] value (`value + tangent ε`).
    #[inline]
    pub const fn dual(self) -> ScalarDual<F> {
        self.dual
    }

    /// Primal scalar value `f(x)`.
    #[inline]
    #[must_use]
    pub const fn value(self) -> F {
        self.dual.value
    }

    /// Forward directional tangent `df(x) · v`.
    #[inline]
    #[must_use]
    pub const fn tangent(self) -> F {
        self.dual.tangent
    }

    /// Borrow the owning [`DualReverseTape`] (for example, to push constants).
    #[inline]
    #[must_use]
    pub const fn tape(self) -> &'t DualReverseTape<F> {
        self.tape
    }

    /// Return `true` if both primal value and forward tangent are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.dual.value.is_finite() && self.dual.tangent.is_finite()
    }
}

impl<'t, F: Float> Neg for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        self.tape
            .push_unary(self.id, -ScalarDual::<F>::ONE, -self.dual)
    }
}

impl<'t, F: Float> Add for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.tape.push_binary(
            self.id,
            ScalarDual::ONE,
            rhs.id,
            ScalarDual::ONE,
            self.dual + rhs.dual,
        )
    }
}

impl<'t, F: Float> Sub for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.tape.push_binary(
            self.id,
            ScalarDual::ONE,
            rhs.id,
            -ScalarDual::<F>::ONE,
            self.dual - rhs.dual,
        )
    }
}

impl<'t, F: Float> Mul for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn mul(self, rhs: Self) -> Self {
        self.tape
            .push_binary(self.id, rhs.dual, rhs.id, self.dual, self.dual * rhs.dual)
    }
}

impl<'t, F: Float> Div for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: Self) -> Self {
        let inv = dual_recip(rhs.dual);
        let q = self.dual * inv;

        self.tape.push_binary(self.id, inv, rhs.id, -q * inv, q)
    }
}

impl<'t, F: Float> AddAssign for DualRevVar<'t, F> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<'t, F: Float> SubAssign for DualRevVar<'t, F> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl<'t, F: Float> MulAssign for DualRevVar<'t, F> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<'t, F: Float> DivAssign for DualRevVar<'t, F> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<'t, F: Float> Add<F> for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: F) -> Self {
        self.tape
            .push_unary(self.id, ScalarDual::ONE, self.dual + rhs)
    }
}

impl<'t, F: Float> Sub<F> for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: F) -> Self {
        self.tape
            .push_unary(self.id, ScalarDual::ONE, self.dual - rhs)
    }
}

impl<'t, F: Float> Mul<F> for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: F) -> Self {
        self.tape
            .push_unary(self.id, ScalarDual::constant(rhs), self.dual * rhs)
    }
}

impl<'t, F: Float> Div<F> for DualRevVar<'t, F> {
    type Output = Self;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: F) -> Self {
        let inv = F::ONE / rhs;

        if inv.is_normal() {
            return self
                .tape
                .push_unary(self.id, ScalarDual::constant(inv), self.dual * inv);
        }

        self.tape
            .push_unary(self.id, ScalarDual::constant(inv), self.dual / rhs)
    }
}

impl<'t, F: Float> AddAssign<F> for DualRevVar<'t, F> {
    #[inline]
    fn add_assign(&mut self, rhs: F) {
        *self = *self + rhs;
    }
}

impl<'t, F: Float> SubAssign<F> for DualRevVar<'t, F> {
    #[inline]
    fn sub_assign(&mut self, rhs: F) {
        *self = *self - rhs;
    }
}

impl<'t, F: Float> MulAssign<F> for DualRevVar<'t, F> {
    #[inline]
    fn mul_assign(&mut self, rhs: F) {
        *self = *self * rhs;
    }
}

impl<'t, F: Float> DivAssign<F> for DualRevVar<'t, F> {
    #[inline]
    fn div_assign(&mut self, rhs: F) {
        *self = *self / rhs;
    }
}

macro_rules! impl_left_scalar_dual_rev {
    ($($scalar:ty),+ $(,)?) => {
        $(
            impl<'t> Add<DualRevVar<'t, $scalar>> for $scalar {
                type Output = DualRevVar<'t, $scalar>;

                #[inline]
                fn add(self, rhs: DualRevVar<'t, $scalar>) -> Self::Output {
                    rhs.tape
                        .push_unary(rhs.id, ScalarDual::ONE, self + rhs.dual)
                }
            }

            impl<'t> Sub<DualRevVar<'t, $scalar>> for $scalar {
                type Output = DualRevVar<'t, $scalar>;

                #[inline]
                fn sub(self, rhs: DualRevVar<'t, $scalar>) -> Self::Output {
                    rhs.tape
                        .push_unary(rhs.id, -ScalarDual::<$scalar>::ONE, self - rhs.dual)
                }
            }

            impl<'t> Mul<DualRevVar<'t, $scalar>> for $scalar {
                type Output = DualRevVar<'t, $scalar>;

                #[inline]
                fn mul(self, rhs: DualRevVar<'t, $scalar>) -> Self::Output {
                    rhs.tape
                        .push_unary(rhs.id, ScalarDual::constant(self), self * rhs.dual)
                }
            }

            impl<'t> Div<DualRevVar<'t, $scalar>> for $scalar {
                type Output = DualRevVar<'t, $scalar>;

                #[inline]
                #[allow(clippy::suspicious_arithmetic_impl)]
                fn div(self, rhs: DualRevVar<'t, $scalar>) -> Self::Output {
                    let inv = dual_recip(rhs.dual);
                    let q = inv * self;

                    rhs.tape.push_unary(rhs.id, -q * inv, q)
                }
            }
        )+
    };
}

impl_left_scalar_dual_rev!(f32, f64);
