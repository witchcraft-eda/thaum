#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![deny(unsafe_code)]
//! Physical quantities with compile-time checks and unit-aware input.
//!
//! Start with [`mod@f64`] or [`mod@f32`] for quantities and unit constants.
//! Add [`prelude`] for shared traits. Values are stored in SI units.
//!
//! ```
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//!
//! let load: Resistance = "2.2 kΩ".parse()?;
//! let draw: Current = (3.3 * volt) / load;
//! assert_eq!(format!("{:.2}", draw.display_in(milliampere)), "1.50 mA");
//! # Ok::<(), thaum::ParseQuantityError>(())
//! ```
//!
//! ## Choose an API
//!
//! - [`Reading`] stores a value in its original unit. `millimeter.reading(127.0)` retains the raw number.
//! - [`Catalog`] defines local units. Enable `model` for `QuantitySpace` and `linear_map!`.
//! - Enable `linear` for complex quantities, fixed-size vectors and matrices.
//! - [`accumulation`] provides streaming sums and selectable summation policies.
//! - `thaum-arrays` provides runtime vectors and matrices. `thaum-simd` converts slices in bulk.
//! - `thaum-autodiff` computes forward-mode derivatives, Jacobians, and finite differences.
//! - `thaum-series` stores measurements with one header. `thaum-signals` adds levels and noise.
//! - Enable `serde` for explicit-unit strings and field adapters in `thaum::serde_prefixed`.
//! - `thaum-uncertainty` propagates correlated measurements. `thaum-interval` computes certified bounds.
//! - `thaum-linalg` adds dense, sparse, and iterative solvers. `thaum-tables` interpolates curves and maps.
//!
//! ## Parse and validate
//!
//! ```
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//!
//! let concentration: MolarConcentration = "0.1mol/L".parse()?;
//! concentration.ensure_between_zero_and(0.2 * mole / liter)?;
//! assert_eq!(concentration.in_unit(mole / liter), 0.1);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! All SI base units, the 22 specially named derived units, and all 24 prefixes
//! are available in each precision namespace. Short symbols use explicit imports:
//!
//! ```
//! # extern crate thaum_core as thaum;
//! use thaum::f64::{*, symbols::cm};
//! let distance = 4.0 * cm;
//! let pressure: Pressure = "100kPa".parse()?;
//! assert_eq!(distance.in_unit(meter), 0.04);
//! assert_eq!(pressure.in_unit(pascal), 100_000.0);
//! # Ok::<(), thaum::ParseQuantityError>(())
//! ```
//!
//! ## Arithmetic and quantity kinds
//!
//! Units with the same SI dimensions still retain their quantity kinds:
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let invalid = 1.0 * gray + 1.0 * sievert;
//! ```
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let invalid = 1.0 * hertz + 1.0 * becquerel;
//! ```
//!
//! Registered arithmetic keeps common formulas typed:
//!
//! ```
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let velocity = 3.0 * meter / second;
//! let momentum = (2.0 * kilogram) * velocity;
//! let kinetic: Energy = 0.5 * momentum * velocity;
//! assert_eq!(kinetic, 9.0 * joule);
//! let power: Power = (12.0 * volt) * (2.0 * ampere);
//! assert_eq!(power, 24.0 * watt);
//! let fraction: Ratio = "0.5 1".parse()?;
//! assert_eq!(fraction * (4.0 * meter), 2.0 * meter);
//! # Ok::<(), thaum::ParseQuantityError>(())
//! ```
//!
//! Scaling and reciprocals preserve nominal kinds:
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let invalid: EquivalentDose = (2.0 * gray) * (0.5 * one);
//! ```
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let invalid: Activity = 1.0 / (2.0 * second);
//! ```
//!
//! Scalar force-times-length still requires an explicit energy/torque choice:
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let invalid: Energy = (2.0 * newton) * (3.0 * meter);
//! ```
//!
//! Quantities of different kinds cannot be added:
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let invalid = 1.0 * second + 1.0 * mole / liter;
//! ```
//!
//! Extraction and validation also preserve quantity kinds:
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let concentration = 0.1 * mole / liter;
//! concentration.in_unit(second);
//! ```
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! (0.1 * mole / liter).ensure_between_zero_and(1.0 * second);
//! ```
//!
//! Numeric precisions are separate types:
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! let single = 1.0_f32 * thaum::f32::second;
//! let double = 1.0_f64 * thaum::f64::second;
//! let invalid = single + double;
//! ```
//!
//! ## Temperature points and differences
//!
//! ```
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let ambient = celsius.at(20.0);
//! let hot = ambient + 60.0 * delta_kelvin;
//! assert_eq!((hot - ambient).in_unit(delta_celsius), 60.0);
//! assert_eq!(hot.in_unit(celsius), 80.0);
//! ```
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let invalid = celsius.at(20.0) + celsius.at(80.0);
//! ```
//!
//! Scaling temperature uses its Kelvin value, with absolute zero as the origin:
//!
//! ```
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let doubled = celsius.at(20.0) * 2.0;
//! assert_eq!(doubled.in_unit(kelvin), 586.3);
//! assert_eq!(kelvin.at(600.0) / kelvin.at(300.0), 2.0);
//! ```
//!
//! Temperature points still cannot be summed:
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let invalid: Temperature = [celsius.at(20.0), celsius.at(30.0)].iter().sum();
//! ```
//!
//! Numeric conveniences preserve quantity kinds:
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let invalid = (2.0 * meter).clamp(1.0 * second, 3.0 * second);
//! ```
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let mut length = 2.0 * meter;
//! length *= 3.0 * second;
//! ```
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let invalid = 20.0 * celsius;
//! ```
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let invalid = (5.0 * delta_kelvin).in_unit(celsius);
//! ```
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let invalid = (5.0 * watt) * celsius.at(20.0);
//! ```

// Compile the examples readers copy from the package page.
#[cfg(all(doctest, feature = "std"))]
#[doc = include_str!("../README.md")]
mod readme {}

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub mod accumulation;
#[cfg(feature = "alloc")]
pub mod axis;
#[cfg(feature = "alloc")]
mod catalog;
#[cfg(feature = "linear")]
mod complex;
mod constants;
pub mod dbu;
#[cfg(feature = "model")]
pub mod differentiation;
mod dimension;
#[cfg(feature = "d-si")]
pub mod dsi;
#[cfg(feature = "alloc")]
mod dyn_quantity;
#[cfg(feature = "exact")]
pub mod exact;
#[cfg(feature = "model")]
pub mod family;
pub mod format;
#[cfg(feature = "linear")]
mod frame;
mod grid;
#[cfg(kani)]
mod kani_proofs;
#[cfg(feature = "model")]
mod linear_map;
#[cfg(feature = "linear")]
mod matrix;
mod measurement;
mod number;
mod numeric;
pub mod packs;
pub mod parsing;
#[allow(unsafe_code)]
mod physical_quantity;
mod prefixed;
mod quantity;
mod ratio;
mod reading;
#[cfg(feature = "alloc")]
mod runtime;
mod sample;
#[cfg(feature = "serde")]
mod serde_support;
mod si;
#[cfg(feature = "linear")]
pub mod solver;
#[cfg(feature = "model")]
mod space;
#[cfg(feature = "model")]
pub mod state;
mod tolerance;
#[cfg(feature = "alloc")]
pub mod ucum;
mod unit;
mod unit_exports {
    include!(concat!(env!("OUT_DIR"), "/unit_exports.rs"));
    pub(crate) use {imperial_unit_constants, si_unit_constants};
}
mod validation;
#[cfg(feature = "linear")]
mod vector;

#[cfg(feature = "linear")]
use broomstick_core::scaled;
#[cfg(feature = "linear")]
pub(crate) use broomstick_views::{MatrixView, MatrixViewMut, VectorView, VectorViewMut};

/// Scale types for annotations such as `Reading<Length, Millimeter>`.
/// A unit's `reading` method infers these types in most expressions.
pub mod scales {
    pub use DegreeCelsius as Celsius;
    pub use DegreeFahrenheit as Fahrenheit;

    /// A product written in the same order as the unit expression.
    pub type Product<L, R> = crate::unit::Compound<L, R, false>;
    /// A quotient written in the same order as the unit expression.
    pub type Quotient<L, R> = crate::unit::Compound<L, R, true>;

    include!(concat!(env!("OUT_DIR"), "/scale_names.rs"));
}

#[doc(hidden)]
pub mod __custom {
    pub use crate::unit::{Entry, Named, RuntimeScale, custom_scale, custom_unit};
}

// --- Core quantities, units, readings, and formatting ---

pub use accumulation::{
    Accumulable, Accumulator, BlockedNeumaier, Kahan, Naive, Neumaier, SumAlgorithm, SumExt,
    WideNeumaier,
};
#[cfg(feature = "alloc")]
pub use axis::{
    AxisFormatError, AxisFormatterOptions, AxisScaleFormatter, AxisScaleKind, AxisTick,
    AxisUnitStyle, DbScaleKind, DimensionGroupKey, FormattedAxis, PhaseAxisMode, PhaseUnit,
    StripGroup, TickPlacementMode, aligned_spine_chars, group_into_strips,
    split_wrapped_phase_segments, unwrap_phase_deg, unwrap_phase_rad,
};
pub use constants::{ConstantKind, ConstantMetadata};
pub use dbu::{
    DbuArea, DbuBox, DbuCoord, DbuError, DbuLength, polygon_area_exact,
    polygon_signed_double_area_exact,
};
#[cfg(feature = "d-si")]
pub use dsi::{
    DsiCoverageInterval, DsiDistribution, DsiError, DsiExpandedUncertainty, DsiReal, DsiRealDyn,
    DsiRealList,
};
#[cfg(feature = "alloc")]
pub use dyn_quantity::DynQuantity;
pub use format::{
    DisplayIn, DisplayLatex, DisplaySi, DisplayStyle, DisplayUnicode, DisplayUnit, DisplayWith,
    UnitNotation, select_si_prefix,
};
#[cfg(feature = "alloc")]
pub use format::{
    display_latex, display_unicode, format_engineering, format_engineering_with, format_si,
    format_unit_latex, format_unit_unicode, normalize_ascii_unit_symbol,
};
pub use grid::{
    DbuScale, Grid, GridError, IntegerGrid, Interval, Intervals, QuantityRangeExt, Rounding, Steps,
    TryIntervals,
};
pub use measurement::{LocalValue, UncertainValue};
pub use number::{Number, NumberRepresentation};
pub use numeric::{Coordinate, FloatClassification, RealScalar};
#[cfg(feature = "alloc")]
pub use parsing::ParseQuantityError;
#[cfg(feature = "alloc")]
pub use parsing::spice::{SpiceCaseMode, SpiceDialect};
#[doc(hidden)]
pub use physical_quantity::RawSampleSlice;
pub use physical_quantity::{PhysicalKind, PhysicalQuantity, ScalarStorage};
#[cfg(feature = "alloc")]
pub use prefixed::{PrefixedUnit, QuantityKind, format_ascii_prefixed, format_ascii_prefixed_f32};
pub use prefixed::{select_ascii_prefix_exact, select_ascii_prefix_exact_f32};
pub use quantity::{
    AbsolutePressure, DivKind, GaugePressure, LinearKind, MulKind, PressureError, Quantity,
    ReciprocalKind, SqrtKind, Temperature, kinds,
};
pub use ratio::{Percent, Ppb, Ppm};
pub use reading::{Reading, ReadingError, ReadingQuantity};
#[cfg(feature = "alloc")]
pub use runtime::{
    LogScale, PressureReference, RuntimeQuantity, RuntimeReading, RuntimeTarget, RuntimeUnit,
    UnitConversion,
};
#[cfg(feature = "alloc")]
pub use sample::SeriesSample;
pub use sample::{SampleValue, Slope};
#[cfg(feature = "serde")]
pub use serde_support::{canonical as serde_canonical, prefixed as serde_prefixed};
pub use si::SiPrefix;
pub use tolerance::{Tolerance, ToleranceError, ToleranceValue};
pub use unit::{StaticUnit, TemperatureScale, TemperatureUnit, Unit, UnitSpec};
#[doc(hidden)]
pub use unit::{UnitDiv, UnitMul};
pub use validation::RangeError;

#[cfg(feature = "serde")]
pub use catalog::CatalogSeed;
#[cfg(feature = "alloc")]
pub use catalog::{
    Catalog, CatalogError, CatalogQuantity, CatalogUnit, UnitDefinition, UnitDescription, UnitScale,
};

// --- Linear algebra, frames, and complex quantities (`linear`) ---

#[cfg(feature = "linear")]
pub use broomstick_complex::ComplexFactor;
#[cfg(feature = "linear")]
pub use broomstick_sum::NormalizeError;
#[cfg(feature = "linear")]
pub use complex::{AngleScalar, Complex, ComplexExt};
#[cfg(feature = "linear")]
pub use frame::{Frame, Unframed};
#[cfg(feature = "linear")]
pub use matrix::{Matrix, Matrix2, Matrix3, MatrixFactorization};
#[cfg(feature = "linear")]
pub use solver::SolveError;
#[cfg(feature = "linear")]
pub use vector::{CrossProduct, DotProduct, Vector, Vector2, Vector3, VectorFactor};

// --- Spaces, linear maps, and state conventions (`model`) ---

#[cfg(feature = "model")]
pub use differentiation::DifferentiationError;
#[cfg(feature = "model")]
pub use family::QuantityFamily;
#[doc(hidden)]
#[cfg(feature = "model")]
pub use linear_map::MapCoefficient;
#[cfg(feature = "model")]
pub use linear_map::{FieldComponents, LinearMap, LinearMapBuilder, LinearMapFactorization};
#[cfg(feature = "model")]
pub use space::{QuantitySpace, RateFactor, RateSpace, SpaceField, SpaceValue, TimeDerivative};
#[cfg(feature = "model")]
pub use state::{AffineState, RotationError, StateError, StateSpace};
#[doc(hidden)]
#[cfg(feature = "model")]
pub use thaum_macros::{__linear_map, __quantity_space, __state_space};
#[cfg(feature = "model")]
pub use thaum_macros::{QuantitySpace, StateSpace};
#[cfg(feature = "model")]
pub use thaum_model::CoordinateCountError;
#[cfg(feature = "model")]
pub use thaum_model::evaluation::{
    EvaluationError, Model, NewtonOptions, NewtonReport, StepError, Trial,
};
#[cfg(feature = "model")]
pub use tolerance::SpaceTolerance;

// --- Upstream numerical primitives ---

pub use broomstick_core::{
    Arithmetic, Conjugate, Elementary, Field, Float, Magnitude, One, Real, Scalar, Zero,
};
pub use broomstick_sum::sum_products;
#[cfg(feature = "views")]
pub use broomstick_views::{Layout, LayoutError, Shape, ShapeError, Strides};
#[cfg(feature = "num-traits")]
pub use num_traits;

/// Conversion primitives shared by the catalog, wire formats and slice routines.
pub mod conversion {
    pub use crate::si::is_prefixable_symbol;
    pub use crate::unit::{
        AffineScale, LinearScale, pow10_exact, scale_from_prefix_exact, scale_to_prefix_exact,
    };

    /// Multiplicative SI scale and optional precomputed inverse.
    pub fn linear_scale<Q>(unit: &crate::Unit<Q, impl crate::UnitSpec>) -> (f64, Option<f64>) {
        unit.spec.factors()
    }

    /// Multiplicative scale and offset of a temperature point.
    pub fn affine_scale<Q, S>(unit: &crate::TemperatureUnit<Q, S>) -> (f64, f64) {
        (unit.scale.apply(1.0), unit.offset)
    }
}

#[cfg(feature = "model")]
/// Construct a checked linear map from equations or named coefficients.
/// See [`LinearMap`] for supported expressions and examples.
#[macro_export]
macro_rules! linear_map {
    ($($body:tt)*) => {
        $crate::__linear_map!($crate; $($body)*)
    };
}

/// Quantities and unit constants backed by `f64`.
pub mod f64 {
    crate::quantity::quantity_module!(f64);
}

/// Quantities and unit constants backed by `f32`.
pub mod f32 {
    crate::quantity::quantity_module!(f32);
}

include!(concat!(env!("OUT_DIR"), "/si_tests.rs"));

/// Shared traits. Select quantity precision with `thaum::f32::*` or `thaum::f64::*`.
pub mod prelude {
    #[cfg(feature = "linear")]
    pub use crate::ComplexExt;
    #[cfg(feature = "model")]
    pub use crate::differentiation::{
        AbsoluteTemperature, CheckedBranch, RealFunctions, SquareRoot, Trig,
    };
    #[cfg(feature = "model")]
    pub use crate::state::{BodyUpdate, Linear, WorldUpdate};
    pub use crate::{
        Arithmetic, Coordinate, FloatClassification, One, QuantityRangeExt, RealScalar, Zero,
        assert_close, assert_contains,
    };
    #[cfg(feature = "model")]
    pub use crate::{
        QuantityFamily, QuantitySpace, StateSpace, TimeDerivative, linear_map, quantity_space,
        state_space,
    };
}
