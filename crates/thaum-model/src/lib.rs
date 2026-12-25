#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
//! Fixed coordinate spaces and maps, independent of any particular unit catalog.
#![deny(missing_docs)]
#![forbid(unsafe_code)]

#[cfg(all(test, not(feature = "std")))]
extern crate std;

use broomstick_core::{Coordinate, Float as RealScalar, Zero};
use gemmstone_fixed::SolveError;
/// Model evaluation, trial acceptance, and Newton solver options.
pub mod evaluation;
/// Typed linear maps between named quantity spaces.
pub mod linear_map;
/// State update conventions and manifold errors.
pub mod state;
pub use linear_map::{
    FieldComponents, LinearMap, LinearMapBuilder, LinearMapFactorization, MapCoefficient,
};
pub use state::{RotationError, StateError};

/// Generated rate-family operations used to dispatch scalar and time scaling.
pub trait RateSpace: QuantitySpace {
    /// State-increment space produced by integrating this rate over time.
    type State: QuantitySpace<Scalar = Self::Scalar>;
    /// Time quantity type that integrates this rate into [`Self::State`].
    type Time: Coordinate<Repr = Self::Scalar>;

    /// Scale every rate component by a dimensionless scalar factor.
    fn scaled(self, factor: Self::Scalar) -> Self;
    /// Integrate the rate over a time step `dt` into a state increment.
    fn integrated(self, dt: Self::Time) -> Self::State;
}

/// A scalar preserves a rate space; a time step produces its state increment.
pub trait RateFactor<R: RateSpace> {
    /// Result of multiplying `self` with a rate of type `R`.
    type Output;

    /// Apply this factor to a rate value.
    fn apply(self, rate: R) -> Self::Output;
}

impl<R: RateSpace<Scalar = f64>> RateFactor<R> for f64 {
    type Output = R;

    fn apply(self, rate: R) -> R {
        rate.scaled(self)
    }
}

impl<R: RateSpace<Scalar = f32>> RateFactor<R> for f32 {
    type Output = R;

    fn apply(self, rate: R) -> R {
        rate.scaled(self)
    }
}

/// A slice did not cover exactly one coordinate record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("expected {expected} coordinates, got {actual}")]
pub struct CoordinateCountError {
    /// Expected number of scalar coordinates.
    pub expected: usize,
    /// Actual slice length supplied by the caller.
    pub actual: usize,
}

/// A scalar, homogeneous vector, or nested record flattened into a linear space.
pub trait SpaceValue: Copy {
    /// Underlying floating-point scalar type.
    type Scalar: RealScalar;
    /// Number of canonical SI scalar coordinates in this value.
    const DIMENSION: usize;

    /// Write exactly `DIMENSION` SI components in field order, flattening nested records.
    /// Use [`Self::try_write_coordinates`] for a slice of unknown length.
    fn write_coordinates(self, target: &mut [Self::Scalar]);

    /// Reconstruct the value from exactly `DIMENSION` components in the same order.
    /// Use [`Self::try_read_coordinates`] when the length is supplied at runtime.
    fn read_coordinates(source: &[Self::Scalar]) -> Self;

    /// Write a record in declaration order. A length mismatch leaves the slice untouched.
    ///
    /// # Errors
    ///
    /// Returns [`CoordinateCountError`] when `target.len() != Self::DIMENSION`.
    fn try_write_coordinates(
        self,
        target: &mut [Self::Scalar],
    ) -> Result<(), CoordinateCountError> {
        if target.len() != Self::DIMENSION {
            return Err(CoordinateCountError {
                expected: Self::DIMENSION,
                actual: target.len(),
            });
        }
        self.write_coordinates(target);
        Ok(())
    }

    /// Read one complete record in declaration order.
    ///
    /// # Errors
    ///
    /// Returns [`CoordinateCountError`] when `source.len() != Self::DIMENSION`.
    fn try_read_coordinates(source: &[Self::Scalar]) -> Result<Self, CoordinateCountError> {
        if source.len() != Self::DIMENSION {
            return Err(CoordinateCountError {
                expected: Self::DIMENSION,
                actual: source.len(),
            });
        }
        Ok(Self::read_coordinates(source))
    }
}

impl<S: QuantitySpace + Copy> SpaceValue for S {
    type Scalar = S::Scalar;
    const DIMENSION: usize = S::DIMENSION;

    fn write_coordinates(self, target: &mut [Self::Scalar]) {
        target.copy_from_slice(self.into_coordinates().as_ref());
    }

    fn read_coordinates(source: &[Self::Scalar]) -> Self {
        let mut values = Self::splat(Self::Scalar::zero());
        values.as_mut().copy_from_slice(source);
        Self::from_coordinates(values)
    }
}

/// Named linear coordinates with fixed-size, stack-allocated storage.
pub trait QuantitySpace: Sized {
    /// Underlying floating-point scalar type.
    type Scalar: RealScalar;
    /// Fixed-size array storage holding one entry per coordinate.
    type Array<T: Copy>: Copy + AsRef<[T]> + AsMut<[T]>;
    /// Number of scalar coordinates in the space.
    const DIMENSION: usize;

    /// Construct an array filled with `value`.
    fn splat<T: Copy>(value: T) -> Self::Array<T>;

    /// Return the canonical SI components in field order.
    fn into_coordinates(self) -> Self::Array<Self::Scalar>;

    /// Reconstruct a value from the components returned by [`Self::into_coordinates`].
    fn from_coordinates(values: Self::Array<Self::Scalar>) -> Self;
}

/// A generated field selector tying a coordinate kind to its containing space.
#[derive(Debug)]
pub struct SpaceField<S, Q> {
    pub(crate) index: usize,
    marker: core::marker::PhantomData<fn() -> (S, Q)>,
}

impl<S, Q> Copy for SpaceField<S, Q> {}
impl<S, Q> Clone for SpaceField<S, Q> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S, Q> SpaceField<S, Q> {
    /// Implementation hook for generated field selectors.
    #[doc(hidden)]
    pub const fn __new(index: usize) -> Self {
        Self {
            index,
            marker: core::marker::PhantomData,
        }
    }
}

macro_rules! scalar_space {
    ($ty:ty) => {
        impl QuantitySpace for $ty {
            type Scalar = $ty;
            type Array<T: Copy> = [T; 1];
            const DIMENSION: usize = 1;
            fn splat<T: Copy>(value: T) -> Self::Array<T> {
                [value]
            }
            fn into_coordinates(self) -> [Self; 1] {
                [self]
            }
            fn from_coordinates([value]: [Self; 1]) -> Self {
                value
            }
        }
    };
}
scalar_space!(f32);
scalar_space!(f64);
