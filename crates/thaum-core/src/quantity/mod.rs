//! Parametric quantity types and precision-specific public namespaces (`f64`, `f32`).

pub(crate) mod parametric;
mod pressure;
#[cfg(feature = "linear")]
mod shapes;
mod special;
mod temperature;

pub(crate) use parametric::{
    BuiltinLinearKind, ScalarDiv, ScalarMul, registered_quantities, sealed_kind,
};
#[cfg(feature = "linear")]
pub use parametric::{CrossKind, DotKind};
pub use parametric::{
    DivKind, KindOutput, LinearKind, MulKind, Quantity, ReciprocalKind, SqrtKind,
    ThermodynamicDivKind, ThermodynamicMulKind, kinds,
};
pub use pressure::{AbsolutePressure, GaugePressure, PressureError};
#[cfg(feature = "linear")]
pub(crate) use shapes::{
    diagonal_constructor, left_complex_scaling, left_shape_scaling, shape_constructors,
    shape_namespace,
};
pub use temperature::Temperature;

macro_rules! quantity_module {
    ($scalar:ty) => {
        #[cfg(feature = "model")]
        pub use crate::SpaceTolerance;
        #[cfg(feature = "alloc")]
        pub use crate::{Catalog, PrefixedUnit, UnitDefinition};
        pub use crate::{
            DisplayIn, DisplaySi, Percent, Ppm, PressureError, QuantityRangeExt, Reading, Tolerance,
        };
        /// Dimensionless number in this namespace's scalar precision.
        pub type Number = crate::Number<$scalar>;
        /// Absolute thermodynamic temperature point in this namespace's scalar precision.
        pub type Temperature = crate::Temperature<$scalar>;
        /// Vacuum-referenced absolute pressure in this namespace's scalar precision.
        pub type AbsolutePressure = crate::AbsolutePressure<$scalar>;
        /// Reference-relative gauge pressure in this namespace's scalar precision.
        pub type GaugePressure = crate::GaugePressure<$scalar>;
        #[cfg(feature = "linear")]
        crate::quantity::shape_namespace!($scalar);
        crate::quantity::registered_quantities!($scalar);
        crate::unit_exports::si_unit_constants!();
        crate::constants::physical_constants!($scalar);

        /// US customary and imperial units, normalized to SI internally.
        pub mod imperial {
            use super::{
                Energy, Force, Length, Mass, Power, Pressure, Temperature, TemperatureDifference,
                Torque, Velocity, Volume,
            };
            crate::unit_exports::imperial_unit_constants!();
        }
    };
}

pub(crate) use quantity_module;
