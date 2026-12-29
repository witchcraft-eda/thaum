//! Runtime vectors and matrices for typed quantities.
//!
//! Import [`mod@f64`] or [`mod@f32`] for precision-specific constructors, units and
//! operations on borrowed views. The crate root exposes the generic containers.
//! Fixed-size vectors and matrices from `thaum` interoperate via `.view()`.
#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(all(test, not(feature = "std")))]
extern crate std;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}

mod aligned;
#[cfg(feature = "model")]
mod family;
mod field3;
mod gemm;
mod iteration;
mod matrix;

mod numerical;
#[cfg(feature = "serde")]
mod serde_support;
mod vector;
mod views;

pub use aligned::AlignedQuantityBuffer;
pub use broomstick_views::MatrixLayout;
#[doc(inline)]
pub use broomstick_views::{
    MatrixView, MatrixViewMut, VectorView, VectorViewMut, ViewIter as DynamicIter,
    ViewIterMut as DynamicIterMut,
};
pub use field3::{Field3AoSoA, Field3Block, Field3SoA};
pub use gemm::GemmProduct;
#[cfg(feature = "linalg")]
pub use gemmstone_core::{Executor, MemBuffer, MemStack, StackReq};
pub use matrix::{DynamicMatrix, RowsError, SharedMatrix};
pub use thaum::{LayoutError, ShapeError};
pub use vector::{DynamicVector, SharedVector};
pub use views::{
    ComplexMatrixViewExt, ComplexVectorViewExt, QuantityMatrixViewExt, QuantityVectorViewExt,
};

use alloc::vec::Vec;
use broomstick_views::{check_shape as shape, checked_count as count};

/// Extension traits for operations on shared vector and matrix views.
pub mod prelude {
    pub use crate::{
        ComplexMatrixViewExt, ComplexVectorViewExt, QuantityMatrixViewExt, QuantityVectorViewExt,
    };
}

// Concrete implementations give unannotated literals the imported precision.
// The generated registry supplies a second argument for each linear quantity.
macro_rules! dynamic_constructors {
    ($component:ty $(, $_precision:ty)?) => {
        impl DynamicVectorConstructor<$component> for crate::DynamicVector<$component> {
            fn from_vec(values: Vec<$component>) -> Self {
                Self::from(values)
            }
        }
        impl DynamicMatrixConstructor<$component> for crate::DynamicMatrix<$component> {
            fn from_rows(rows: Vec<Vec<$component>>) -> Result<Self, crate::RowsError> {
                Self::try_from(rows)
            }
        }
    };
}

macro_rules! dynamic_complex_constructors {
    ($component:ty $(, $_precision:ty)?) => {
        dynamic_constructors!(thaum::Complex<$component>);
    };
}

macro_rules! precision {
    ($scalar:ident) => {
        #[doc = concat!("Runtime shapes, typed quantities and constructors for `", stringify!($scalar), "`.")]
        pub mod $scalar {
            use alloc::{boxed::Box, vec::Vec};
            pub use thaum::$scalar::*;
            pub use crate::{
                AlignedQuantityBuffer, ComplexMatrixViewExt, ComplexVectorViewExt, DynamicIter,
                DynamicIterMut, Field3AoSoA, Field3Block, Field3SoA, GemmProduct, MatrixLayout,
                MatrixView, MatrixViewMut, QuantityMatrixViewExt, QuantityVectorViewExt,
                ShapeError, VectorView, VectorViewMut,
            };
            #[doc = concat!("Owned runtime matrix defaulting to `", stringify!($scalar), "` components.")]
            pub type DynamicMatrix<Q = $scalar, B = Box<[Q]>> = crate::DynamicMatrix<Q, B>;
            #[doc = concat!("Owned runtime vector defaulting to `", stringify!($scalar), "` components.")]
            pub type DynamicVector<Q = $scalar, B = Box<[Q]>> = crate::DynamicVector<Q, B>;
            #[doc = concat!("Shared runtime matrix defaulting to `", stringify!($scalar), "` components.")]
            pub type SharedMatrix<Q = $scalar> = crate::SharedMatrix<Q>;
            #[doc = concat!("Shared runtime vector defaulting to `", stringify!($scalar), "` components.")]
            pub type SharedVector<Q = $scalar> = crate::SharedVector<Q>;
            /// Precision-selected constructor. Generic code uses `From<Vec<Q>>`.
            pub trait DynamicVectorConstructor<Q>: Sized {
                /// Construct a vector from `values` using this precision namespace.
                fn from_vec(values: Vec<Q>) -> Self;
            }
            /// Precision-selected row constructor. Generic code uses `TryFrom<Vec<Vec<Q>>>`.
            pub trait DynamicMatrixConstructor<Q>: Sized {
                /// Construct a column-major matrix from row slices using this precision namespace.
                ///
                /// # Errors
                ///
                /// Returns [`crate::RowsError::RaggedRow`] if rows differ in length, or
                /// [`crate::RowsError::Shape`] if dimensions overflow or allocation fails.
                fn from_rows(rows: Vec<Vec<Q>>) -> Result<Self, crate::RowsError>;
            }

            dynamic_constructors!($scalar);
            dynamic_constructors!(Number);
            dynamic_constructors!(Temperature);
            dynamic_constructors!(thaum::Complex<$scalar>);
            dynamic_constructors!(thaum::Complex<Number>);
            thaum::__thaum_linear_kinds!($scalar, dynamic_constructors);
            thaum::__thaum_linear_kinds!($scalar, dynamic_complex_constructors);
        }
    };
}

precision!(f32);
precision!(f64);

fn reserved<Q>(elements: usize) -> Result<Vec<Q>, thaum::ShapeError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|_| thaum::ShapeError::AllocationFailed { elements })?;
    Ok(values)
}
