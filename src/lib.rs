#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![forbid(unsafe_code)]

#[doc(inline)]
pub use thaum_core::*;

#[cfg(feature = "arrays")]
#[doc(inline)]
pub use thaum_arrays as arrays;

#[cfg(feature = "autodiff")]
#[doc(inline)]
pub use thaum_autodiff as autodiff;

#[cfg(feature = "expr")]
#[doc(inline)]
pub use thaum_expr as expr;

#[cfg(feature = "geometry")]
#[doc(inline)]
pub use thaum_geometry as geometry;

#[cfg(feature = "interval")]
#[doc(inline)]
pub use thaum_interval as interval;

#[cfg(any(feature = "linalg-dense", feature = "linalg-sparse"))]
#[doc(inline)]
pub use thaum_linalg as linalg;

#[cfg(feature = "materials")]
#[doc(inline)]
pub use thaum_materials as materials;

#[cfg(feature = "mesh")]
#[doc(inline)]
pub use thaum_mesh as mesh;

#[cfg(feature = "model")]
#[doc(inline)]
pub use thaum_model as model;

#[cfg(feature = "series")]
#[doc(inline)]
pub use thaum_series as series;

#[cfg(feature = "signals")]
#[doc(inline)]
pub use thaum_signals as signals;

#[cfg(feature = "simd")]
#[doc(inline)]
pub use thaum_simd as simd;

#[cfg(feature = "tables")]
#[doc(inline)]
pub use thaum_tables as tables;

#[cfg(feature = "uncertainty")]
#[doc(inline)]
pub use thaum_uncertainty as uncertainty;

#[cfg(all(doctest, feature = "full", feature = "spectral"))]
#[doc = include_str!("../tests/compile_fail/safety_matrix.md")]
mod compile_fail_matrix {}
