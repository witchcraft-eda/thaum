//! A measurement and the linear difference used to describe its uncertainty.
use crate::{Arithmetic, ConstantMetadata, Coordinate, RealScalar};

/// Scalar point and the linear difference used by differentiation, tables,
/// uncertainty and local state updates. Reconstruction may leave the domain.
pub trait LocalValue: Copy {
    /// Backing floating-point precision.
    type Scalar: RealScalar;
    /// Linear difference type representing local displacements and uncertainties.
    type Difference: Coordinate<Scalar = Self::Scalar>;

    /// Return the nominal coordinate in canonical SI units as `f64`.
    fn nominal_si_f64(self) -> f64;

    /// Reconstruct a value from a canonical SI `f64` coordinate, returning `None` if outside the valid domain.
    fn try_from_nominal_si_f64(si: f64) -> Option<Self>;

    /// Borrow contiguous raw float storage when `Self` is transparently backed by `f64` or `f32`.
    #[doc(hidden)]
    #[inline(always)]
    fn raw_local_slice(_values: &[Self]) -> Option<crate::physical_quantity::RawSampleSlice<'_>> {
        None
    }
}

/// Measurements which can represent every floating-point nominal coordinate.
pub trait UncertainValue: LocalValue {
    /// Construct a value from a canonical SI `f64` coordinate.
    fn from_nominal_si_f64(si: f64) -> Self;
}

impl<Q: Coordinate> LocalValue for Q {
    type Scalar = Q::Scalar;
    type Difference = Self;
    #[inline(always)]
    fn nominal_si_f64(self) -> f64 {
        self.into_si().to_f64()
    }
    #[inline(always)]
    fn try_from_nominal_si_f64(si: f64) -> Option<Self> {
        let value = Q::Scalar::from_f64(si);
        value.is_finite().then(|| Self::from_si(value))
    }
    #[inline(always)]
    fn raw_local_slice(values: &[Self]) -> Option<crate::physical_quantity::RawSampleSlice<'_>> {
        Q::raw_coordinate_slice(values)
    }
}
impl<Q: Coordinate> UncertainValue for Q {
    #[inline(always)]
    fn from_nominal_si_f64(si: f64) -> Self {
        Self::from_si(Q::Scalar::from_f64(si))
    }
}

impl<F: RealScalar> LocalValue for crate::Temperature<F> {
    type Scalar = F;
    type Difference = crate::Quantity<crate::kinds::TemperatureDifference, F>;

    #[inline(always)]
    fn nominal_si_f64(self) -> f64 {
        self.as_kelvin().to_f64()
    }

    #[inline(always)]
    fn try_from_nominal_si_f64(si: f64) -> Option<Self> {
        let v = F::from_f64(si);
        v.is_finite().then(|| Self::from_kelvin(v))
    }

    #[inline(always)]
    fn raw_local_slice(values: &[Self]) -> Option<crate::physical_quantity::RawSampleSlice<'_>> {
        crate::physical_quantity::temperature_sample_slice(values)
    }
}

impl<F: RealScalar> UncertainValue for crate::Temperature<F> {
    #[inline(always)]
    fn from_nominal_si_f64(si: f64) -> Self {
        Self::from_kelvin(F::from_f64(si))
    }
}

impl<F: RealScalar> LocalValue for crate::GaugePressure<F> {
    type Scalar = F;
    type Difference = crate::Quantity<crate::kinds::PressureDifference, F>;

    #[inline(always)]
    fn nominal_si_f64(self) -> f64 {
        self.pressure().into_si().to_f64()
    }

    #[inline(always)]
    fn try_from_nominal_si_f64(si: f64) -> Option<Self> {
        crate::Quantity::<crate::kinds::Pressure, F>::from_si(F::from_f64(si))
            .gauge()
            .ok()
    }

    #[inline(always)]
    fn raw_local_slice(values: &[Self]) -> Option<crate::physical_quantity::RawSampleSlice<'_>> {
        crate::physical_quantity::gauge_pressure_sample_slice(values)
    }
}

impl<F: RealScalar> UncertainValue for crate::GaugePressure<F> {
    #[inline(always)]
    fn from_nominal_si_f64(si: f64) -> Self {
        crate::GaugePressure(crate::Quantity::from_si(F::from_f64(si)))
    }
}

impl<F: RealScalar> LocalValue for crate::AbsolutePressure<F> {
    type Scalar = F;
    type Difference = crate::Quantity<crate::kinds::PressureDifference, F>;

    #[inline(always)]
    fn nominal_si_f64(self) -> f64 {
        self.pressure().into_si().to_f64()
    }

    #[inline(always)]
    fn try_from_nominal_si_f64(si: f64) -> Option<Self> {
        crate::Quantity::<crate::kinds::Pressure, F>::from_si(F::from_f64(si))
            .absolute()
            .ok()
    }

    #[inline(always)]
    fn raw_local_slice(values: &[Self]) -> Option<crate::physical_quantity::RawSampleSlice<'_>> {
        crate::physical_quantity::abs_pressure_sample_slice(values)
    }
}

impl ConstantMetadata {
    /// Whether this metadata was generated for this exact kind and precision.
    pub fn describes<Q: 'static>(&self) -> bool {
        self.quantity == core::any::TypeId::of::<Q>()
    }

    /// Return the standard uncertainty only for the corresponding constant kind.
    pub fn standard_uncertainty<Q: UncertainValue + 'static>(&self) -> Option<Q::Difference> {
        self.describes::<Q>().then(|| {
            Q::Difference::from_si(<Q::Scalar as RealScalar>::from_f64(
                self.standard_uncertainty_si,
            ))
        })
    }
}
