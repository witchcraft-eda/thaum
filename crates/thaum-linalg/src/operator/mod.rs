//! Typed operators (`Operator<Domain, Codomain>`), heterogeneous [`PartitionedSpace`],
//! and pattern-locked `TypedCoo` / `TypedStampSlot` sparse assembly.
//!
//! Mixed-unit `LinearMap` operators do not expose a fake typed transpose:
//! ```compile_fail
//! use thaum_arrays::f64::*;
//! use thaum::{QuantitySpace, linear_map};
//! #[derive(Clone, Copy, QuantitySpace)]
//! struct Disp { x: Length }
//! #[derive(Clone, Copy, QuantitySpace)]
//! struct ForceState { f: Force }
//! let map = linear_map! { Disp => ForceState { f: { x: 2.0 * newton / meter } } };
//! let _invalid = map.transpose();
//! ```

pub mod partitioned;
#[cfg(feature = "sparse")]
pub mod typed_sparse;

pub use partitioned::{
    BlockId, DualVector, OperatorError, PartitionedSpace, PartitionedSpaceBuilder,
    PartitionedVector, PartitionedVectorView, PartitionedVectorViewMut, PhysicalQuantity,
    SpaceBlock,
};
#[cfg(feature = "sparse")]
pub use typed_sparse::{TypedCompressedMat, TypedCoo, TypedStampMap, TypedStampSlot, TypedTriplet};

use gemmstone_core::{Executor, KernelScalar, MemStack, StackReq};
use std::convert::Infallible;
use std::marker::PhantomData;
use std::ops::{Add, Deref, Mul};
use thaum::Zero;
use thaum::{LinearMap, QuantitySpace, ShapeError};
use thaum_arrays::{
    DynamicMatrix, GemmProduct, MatrixView, QuantityMatrixViewExt, VectorView, VectorViewMut,
};

/// Borrowed input/output view contract for a physical vector space.
pub trait VectorSpace {
    /// Borrowed immutable view of a vector in this space.
    type Input<'a>;
    /// Borrowed mutable view of a vector in this space.
    type Output<'a>;
}

/// Static fixed-size [`QuantitySpace`] marker for [`Operator`].
#[derive(Debug)]
pub struct FixedSpace<S>(PhantomData<fn() -> S>);

impl<S: 'static> VectorSpace for FixedSpace<S> {
    type Input<'a> = &'a S;
    type Output<'a> = &'a mut S;
}

/// Runtime homogeneous dynamic vector space marker for [`Operator`].
#[derive(Debug)]
pub struct DynamicSpace<Q>(PhantomData<fn() -> Q>);

impl<Q: 'static> VectorSpace for DynamicSpace<Q> {
    type Input<'a> = VectorView<'a, Q>;
    type Output<'a> = VectorViewMut<'a, Q>;
}

/// Runtime heterogeneous [`PartitionedSpace<T>`] marker for [`Operator`].
#[derive(Debug)]
pub struct Partitioned<T: KernelScalar>(PhantomData<fn() -> T>);

impl<T: KernelScalar> VectorSpace for Partitioned<T> {
    type Input<'a> = PartitionedVectorView<'a, T>;
    type Output<'a> = PartitionedVectorViewMut<'a, T>;
}

/// Vector space with a known real precision for solver residuals.
pub trait ResidualSpace {
    /// Real floating-point scalar type used for residual norms.
    type Real: gemmstone_core::KernelReal;
}

impl<T: KernelScalar> ResidualSpace for Partitioned<T> {
    type Real = T::Real;
}

/// Typed linear operator mapping `Domain` to `Codomain` with borrowed application
/// and explicit workspace requirements (`(&Executor, &mut MemStack)`).
///
/// - [`Self::apply_into`] overwrites `output` by default.
/// - [`Self::apply_add_into`] accumulates into `output`.
pub trait Operator<Domain: VectorSpace, Codomain: VectorSpace> {
    /// Error type returned when operator validation or application fails.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Transient scratch memory required by [`Self::apply_into`] and [`Self::apply_add_into`].
    #[inline]
    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        StackReq::EMPTY
    }

    /// Workspace for backward error and residual diagnostics, separate from application.
    fn backward_error_scratch_req(&self) -> StackReq {
        StackReq::EMPTY
    }

    /// Maximum rowwise `|b - Ax| / (|A||x| + |b|)`, if coefficients are available.
    /// Matrix-free operators can leave this unavailable. Both supported real
    /// precisions are represented exactly by the returned `f64`.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if space validation, scratch allocation, or evaluation fails.
    fn componentwise_backward_error(
        &self,
        _rhs: Codomain::Input<'_>,
        _sol: Domain::Input<'_>,
        _stack: &mut MemStack,
    ) -> Result<Option<f64>, Self::Error> {
        Ok(None)
    }

    /// Optionally visit each `|(Ax - b)[i]|` in row order and return the componentwise
    /// backward error. Accumulate the RHS together with the row products. Returning
    /// `None` without visiting any rows selects a fresh [`Self::apply_into`] call,
    /// whose rounding and cancellation cannot be checked independently.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if space validation, scratch allocation, or evaluation fails.
    fn backward_error_with_residuals(
        &self,
        _rhs: Codomain::Input<'_>,
        _sol: Domain::Input<'_>,
        _stack: &mut MemStack,
        _visit: impl FnMut(usize, gemmstone_core::Scaled<Codomain::Real>),
    ) -> Result<Option<Codomain::Real>, Self::Error>
    where
        Codomain: ResidualSpace,
        Self: Sized,
    {
        Ok(None)
    }

    /// Optional direct application of `D_b⁻¹ A D_x` in normalized coordinates.
    /// Returning `Ok(false)` selects the matrix-free adapter. Operators with explicit
    /// coefficients can scale each entry before multiplying it by the input.
    /// Both views use normalized coordinates and the scales must have the
    /// same precision as the operator's real components.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if space validation, scale checks, or normalized evaluation fail.
    fn apply_normalized_into<R: gemmstone_core::KernelReal>(
        &self,
        _input: Domain::Input<'_>,
        _output: Codomain::Output<'_>,
        _scales: &crate::ScaleDescriptor<R>,
    ) -> Result<bool, Self::Error>
    where
        Self: Sized,
    {
        Ok(false)
    }

    /// Overwrite `output` with `self(input)`.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if input or output spaces or dimensions are incompatible, or if
    /// operator evaluation fails.
    fn apply_into(
        &self,
        input: Domain::Input<'_>,
        output: Codomain::Output<'_>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), Self::Error>;

    /// Accumulate `self(input)` into `output`: `output += self(input)`.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if input or output spaces or dimensions are incompatible, or if
    /// operator evaluation fails.
    fn apply_add_into(
        &self,
        input: Domain::Input<'_>,
        output: Codomain::Output<'_>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), Self::Error>;
}

impl<A, B> Operator<FixedSpace<A>, FixedSpace<B>> for LinearMap<A, B>
where
    A: QuantitySpace + Copy + 'static,
    B: QuantitySpace<Scalar = A::Scalar> + Copy + 'static,
{
    type Error = Infallible;

    fn apply_into(
        &self,
        input: &A,
        output: &mut B,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), Self::Error> {
        *output = *self * *input;
        Ok(())
    }

    fn apply_add_into(
        &self,
        input: &A,
        output: &mut B,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), Self::Error> {
        let delta = (*self * *input).into_coordinates();
        let mut acc = (*output).into_coordinates();
        for (dst, &src) in acc.as_mut().iter_mut().zip(delta.as_ref()) {
            *dst += src;
        }
        *output = B::from_coordinates(acc);
        Ok(())
    }
}

impl<Q, X, Y> Operator<DynamicSpace<X>, DynamicSpace<Y>> for MatrixView<'_, Q>
where
    Q: Copy + Mul<X, Output = Y> + GemmProduct<X>,
    X: Copy + 'static,
    Y: Copy + Zero + Add<Output = Y> + 'static,
{
    type Error = ShapeError;

    fn apply_into(
        &self,
        input: VectorView<'_, X>,
        output: VectorViewMut<'_, Y>,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), Self::Error> {
        QuantityMatrixViewExt::apply_into(self, input, output)
    }

    fn apply_add_into(
        &self,
        input: VectorView<'_, X>,
        mut output: VectorViewMut<'_, Y>,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), Self::Error> {
        if input.len() != self.ncols() {
            return Err(ShapeError::LengthMismatch {
                expected: self.ncols(),
                actual: input.len(),
            });
        }
        if output.len() != self.nrows() {
            return Err(ShapeError::LengthMismatch {
                expected: self.nrows(),
                actual: output.len(),
            });
        }
        for r in 0..self.nrows() {
            let mut sum = Y::zero();
            for c in 0..self.ncols() {
                sum = sum + self[(r, c)] * input[c];
            }
            output[r] = output[r] + sum;
        }
        Ok(())
    }
}

impl<Q, B, X, Y> Operator<DynamicSpace<X>, DynamicSpace<Y>> for DynamicMatrix<Q, B>
where
    B: Deref,
    B::Target: AsRef<[Q]>,
    Q: Copy + Mul<X, Output = Y> + GemmProduct<X>,
    X: Copy + 'static,
    Y: Copy + Zero + Add<Output = Y> + 'static,
{
    type Error = ShapeError;

    fn apply_into(
        &self,
        input: VectorView<'_, X>,
        output: VectorViewMut<'_, Y>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), Self::Error> {
        Operator::apply_into(&self.view(), input, output, exec, stack)
    }

    fn apply_add_into(
        &self,
        input: VectorView<'_, X>,
        output: VectorViewMut<'_, Y>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), Self::Error> {
        self.view().apply_add_into(input, output, exec, stack)
    }
}

/// Matrix-free dynamic operator adapter (e.g., finite-difference PDE stencils) with explicit
/// shape validation and zero dense materialization.
pub struct MatrixFreeOperator<X, Y, F> {
    nrows: usize,
    ncols: usize,
    apply_fn: F,
    marker: PhantomData<fn(X) -> Y>,
}

impl<X, Y, F> std::fmt::Debug for MatrixFreeOperator<X, Y, F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MatrixFreeOperator")
            .field("nrows", &self.nrows)
            .field("ncols", &self.ncols)
            .finish_non_exhaustive()
    }
}

impl<X, Y, F> MatrixFreeOperator<X, Y, F>
where
    X: Copy + 'static,
    Y: Copy + Zero + Add<Output = Y> + 'static,
    F: Fn(VectorView<'_, X>, VectorViewMut<'_, Y>, bool) -> Result<(), ShapeError>,
{
    /// Wrap a stencil closure `f(input, output, accumulate)` with checked runtime dimensions.
    ///
    /// When `accumulate == false`, `f` must overwrite `output`; when `accumulate == true`,
    /// `f` must add its contribution into `output`.
    pub fn new(nrows: usize, ncols: usize, apply_fn: F) -> Self {
        Self {
            nrows,
            ncols,
            apply_fn,
            marker: PhantomData,
        }
    }

    /// Number of output rows.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of input columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }
}

impl<X, Y, F> Operator<DynamicSpace<X>, DynamicSpace<Y>> for MatrixFreeOperator<X, Y, F>
where
    X: Copy + 'static,
    Y: Copy + Zero + Add<Output = Y> + 'static,
    F: Fn(VectorView<'_, X>, VectorViewMut<'_, Y>, bool) -> Result<(), ShapeError>,
{
    type Error = ShapeError;

    fn apply_into(
        &self,
        input: VectorView<'_, X>,
        output: VectorViewMut<'_, Y>,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), Self::Error> {
        if input.len() != self.ncols {
            return Err(ShapeError::LengthMismatch {
                expected: self.ncols,
                actual: input.len(),
            });
        }
        if output.len() != self.nrows {
            return Err(ShapeError::LengthMismatch {
                expected: self.nrows,
                actual: output.len(),
            });
        }
        (self.apply_fn)(input, output, false)
    }

    fn apply_add_into(
        &self,
        input: VectorView<'_, X>,
        output: VectorViewMut<'_, Y>,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), Self::Error> {
        if input.len() != self.ncols {
            return Err(ShapeError::LengthMismatch {
                expected: self.ncols,
                actual: input.len(),
            });
        }
        if output.len() != self.nrows {
            return Err(ShapeError::LengthMismatch {
                expected: self.nrows,
                actual: output.len(),
            });
        }
        (self.apply_fn)(input, output, true)
    }
}

/// Composition `outer ∘ inner` of two dynamic typed operators sharing an intermediate
/// physical space `DynamicSpace<Mid>`, allocating the intermediate buffer on `&mut MemStack`.
#[derive(Debug)]
pub struct ComposedDynamicOperator<Outer, Inner, X, Mid, Y> {
    outer: Outer,
    inner: Inner,
    mid_len: usize,
    marker: PhantomData<fn(X) -> (Mid, Y)>,
}

impl<Outer, Inner, X, Mid, Y> ComposedDynamicOperator<Outer, Inner, X, Mid, Y>
where
    X: Copy + 'static,
    Mid: Copy + Zero + 'static,
    Y: Copy + 'static,
    Inner: Operator<DynamicSpace<X>, DynamicSpace<Mid>, Error = ShapeError>,
    Outer: Operator<DynamicSpace<Mid>, DynamicSpace<Y>, Error = ShapeError>,
{
    /// Compose `outer` after `inner`, allocating `mid_len` intermediate elements on `&mut MemStack`.
    pub fn new(outer: Outer, inner: Inner, mid_len: usize) -> Self {
        Self {
            outer,
            inner,
            mid_len,
            marker: PhantomData,
        }
    }
}

impl<Outer, Inner, X, Mid, Y> Operator<DynamicSpace<X>, DynamicSpace<Y>>
    for ComposedDynamicOperator<Outer, Inner, X, Mid, Y>
where
    X: Copy + 'static,
    Mid: Copy + Zero + 'static,
    Y: Copy + 'static,
    Inner: Operator<DynamicSpace<X>, DynamicSpace<Mid>, Error = ShapeError>,
    Outer: Operator<DynamicSpace<Mid>, DynamicSpace<Y>, Error = ShapeError>,
{
    type Error = ShapeError;

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let mid_req = StackReq::new_aligned::<Mid>(self.mid_len, gemmstone_core::LANE_ALIGN);
        mid_req.and(
            self.inner
                .apply_scratch_req(exec)
                .or(self.outer.apply_scratch_req(exec)),
        )
    }

    fn apply_into(
        &self,
        input: VectorView<'_, X>,
        output: VectorViewMut<'_, Y>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), Self::Error> {
        let (mut mid, stack) =
            stack.make_aligned_with::<Mid>(self.mid_len, gemmstone_core::LANE_ALIGN, |_| {
                Mid::zero()
            });
        self.inner
            .apply_into(input, VectorViewMut::from_slice(&mut mid), exec, stack)?;
        self.outer
            .apply_into(VectorView::from_slice(&mid), output, exec, stack)
    }

    fn apply_add_into(
        &self,
        input: VectorView<'_, X>,
        output: VectorViewMut<'_, Y>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), Self::Error> {
        let (mut mid, stack) =
            stack.make_aligned_with::<Mid>(self.mid_len, gemmstone_core::LANE_ALIGN, |_| {
                Mid::zero()
            });
        self.inner
            .apply_into(input, VectorViewMut::from_slice(&mut mid), exec, stack)?;
        self.outer
            .apply_add_into(VectorView::from_slice(&mid), output, exec, stack)
    }
}
