#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
//! # Compile-time safety
//!
//! Axis and value quantity kinds are checked at compile time:
//!
//! ```compile_fail
//! use thaum::f64::*;
//! use thaum_tables::{Axis, Boundary, Curve, Interpolation};
//!
//! let curve = Curve::new(
//!     Axis::new(vec![0.0 * second, 1.0 * second], Boundary::Clamp),
//!     vec![0.0 * volt, 5.0 * volt],
//!     Interpolation::Linear,
//! ).unwrap();
//! let _ = curve.sample(0.5 * meter);
//! ```
//!
//! ```compile_fail
//! use thaum::f64::*;
//! use thaum_tables::{Axis, Boundary, Curve, Interpolation};
//!
//! let curve = Curve::new(
//!     Axis::new(vec![0.0 * second, 1.0 * second], Boundary::Clamp),
//!     vec![0.0 * volt, 5.0 * volt],
//!     Interpolation::Linear,
//! ).unwrap();
//! let _: Current = curve.sample(0.5 * second).unwrap();
//! ```
//!
//! ```compile_fail
//! use thaum::f64::*;
//! use thaum_tables::Slope;
//!
//! let a: Slope<Time, Voltage> = Slope::try_from_si(1.0).unwrap();
//! let b: Slope<Length, Voltage> = a;
//! let _ = b;
//! ```
#![forbid(unsafe_code)]

extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

mod bicubic;
mod chebyshev;
#[cfg(feature = "complex")]
mod complex_curve;
mod curve;
mod grid;
mod log_curve;
mod makima;
#[cfg(feature = "serde")]
mod serde_support;
mod types;

pub use bicubic::{BicubicGrid, BicubicGridRef, SurfaceGradient};
#[cfg(feature = "complex")]
pub use broomstick_interpolation::ComplexInterpolation;
pub use broomstick_interpolation::{Boundary, Cursor, Error, LogScale, SplineBoundary};
pub use chebyshev::ChebyshevCurve;
#[cfg(feature = "complex")]
pub use complex_curve::ComplexCurve;
pub use curve::{Curve, CurveRef};
pub use grid::{Grid, Table2, Table2Ref, Table3, Table3Ref};
pub use log_curve::LogCurve;
pub use thaum::{SampleValue as Value, Slope};
pub use types::{
    Axis, BicubicData, CurveData, Data, Interpolation, SliceAxis, SliceCurveData, SliceData,
    TypedSplineBoundary,
};

use types::{reconstruct_value, slope_from_native};
