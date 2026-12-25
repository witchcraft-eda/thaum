//! Complex physical quantities backed by [`crate::Complex`].
//!
//! Polar conversions and unit extraction are provided via [`ComplexExt`],
//! re-exported in `thaum::f32::*`, `thaum::f64::*`, and `thaum::prelude::*`.
//!
//! ```
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let impedance = Complex::new(3.0 * ohm, 4.0 * ohm);
//! assert_eq!(impedance.magnitude(), 5.0 * ohm);
//! let current = Complex::new(10.0 * volt, Voltage::ZERO) / impedance;
//! assert!((current.re.in_unit(ampere) - 1.2).abs() < 1e-12);
//! ```
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let invalid = Complex::new(1.0 * meter, 1.0 * second);
//! ```
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let invalid = Complex::new(1.0 * volt, 2.0 * volt) < Complex::from_real(3.0 * volt);
//! ```
//!
//! ```compile_fail
//! # extern crate thaum_core as thaum;
//! use thaum::f64::*;
//! let invalid = Complex::from_polar(1.0 * volt, 90.0);
//! ```

use crate::{Coordinate, Elementary, Float, RealScalar, Unit};
use core::ops::Div;

pub use broomstick_complex::Complex;

/// Relates a real precision to its typed angle for complex polar coordinates.
pub trait AngleScalar: RealScalar {
    /// Typed angle quantity in this precision (e.g. `thaum::f64::Angle`).
    type Angle: Coordinate<Scalar = Self>;
}

impl AngleScalar for f32 {
    type Angle = crate::f32::Angle;
}

impl AngleScalar for f64 {
    type Angle = crate::f64::Angle;
}

/// Quantity-aware polar and unit-extraction methods on [`Complex<Q>`].
pub trait ComplexExt<Q: Coordinate>: Sized
where
    Q::Scalar: RealScalar,
{
    /// Negative magnitudes are allowed and reverse the direction of the phase.
    fn from_polar(magnitude: Q, phase: <Q::Scalar as AngleScalar>::Angle) -> Self
    where
        Q::Scalar: AngleScalar;

    /// Return the principal argument (phase angle) in `[-π, π]`.
    fn phase(self) -> <Q::Scalar as AngleScalar>::Angle
    where
        Q::Scalar: AngleScalar;

    /// Extract both real and imaginary parts in a compatible measurement unit.
    fn in_unit<O, S: crate::UnitSpec>(self, unit: Unit<Q, S>) -> Complex<Q::Scalar>
    where
        Q: Div<Unit<Q, S>, Output = O>,
        O: Into<Q::Scalar>;
}

impl<Q: Coordinate> ComplexExt<Q> for Complex<Q>
where
    Q::Scalar: RealScalar,
{
    fn from_polar(magnitude: Q, phase: <Q::Scalar as AngleScalar>::Angle) -> Self
    where
        Q::Scalar: AngleScalar,
    {
        let (sin, cos) = Elementary::sin_cos(phase.into_si().to_f64());
        let value = magnitude.into_si().to_f64();
        Self::from_cartesian(
            Q::from_si(Q::Scalar::from_f64(value * cos)),
            Q::from_si(Q::Scalar::from_f64(value * sin)),
        )
    }

    fn phase(self) -> <Q::Scalar as AngleScalar>::Angle
    where
        Q::Scalar: AngleScalar,
    {
        Coordinate::from_si(Q::Scalar::from_f64(Float::atan2(
            self.im.into_si().to_f64(),
            self.re.into_si().to_f64(),
        )))
    }

    fn in_unit<O, S: crate::UnitSpec>(self, unit: Unit<Q, S>) -> Complex<Q::Scalar>
    where
        Q: Div<Unit<Q, S>, Output = O>,
        O: Into<Q::Scalar>,
    {
        self.map(|value| (value / unit).into())
    }
}

impl<Q: crate::FloatClassification> crate::FloatClassification for Complex<Q> {
    fn is_finite(&self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    fn is_nan(&self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }

    fn is_infinite(&self) -> bool {
        self.re.is_infinite() || self.im.is_infinite()
    }
}

impl<S: crate::UnitSpec, Q: Copy, T: crate::UnitMul<Q, S>> crate::UnitMul<Q, S> for Complex<T> {
    type Output = Complex<T::Output>;

    fn unit_mul(self, unit: Unit<Q, S>) -> Self::Output {
        self.map(|q| unit * q)
    }
}
