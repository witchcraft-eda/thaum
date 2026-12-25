//! Parse directly at the destination scale. Constructing a reading from text
//! requires the same quantity and unit pairing as the typed constructor.

use alloc::format;
use core::str::FromStr;

use super::{Reading, ReadingError};
use crate::{
    Coordinate, DisplayUnit, ParseQuantityError, PrefixedUnit, Quantity, RealScalar, StaticUnit,
    Unit,
    format::normalize_ascii_unit_symbol,
    kinds,
    parsing::{ParsedUnit, split_quantity},
    unit::{Compound, Entry, Named},
};

pub(crate) trait ScaleFor<P> {
    type Quantity;
}

impl<E: Entry> ScaleFor<f32> for Named<E> {
    type Quantity = E::Single;
}

impl<E: Entry> ScaleFor<f64> for Named<E> {
    type Quantity = E::Double;
}

macro_rules! compound_kind {
    ($divide:literal, $op:ident) => {
        impl<P, L, R, Q> ScaleFor<P> for Compound<L, R, $divide>
        where
            L: ScaleFor<P>,
            R: ScaleFor<P>,
            Unit<L::Quantity, L>: core::ops::$op<Unit<R::Quantity, R>, Output = Unit<Q, Self>>,
        {
            type Quantity = Q;
        }
    };
}

compound_kind!(false, Mul);
compound_kind!(true, Div);

// Mirror the explicit kind conversions on Unit. Equal dimensions alone
// cannot establish which nominal quantities share a unit.
trait AcceptsScale<Kind> {}
impl<Q> AcceptsScale<Q> for Q {}

impl<F> AcceptsScale<Quantity<kinds::Pressure, F>> for Quantity<kinds::PressureDifference, F> {}
impl<F> AcceptsScale<Quantity<kinds::VelocitySquared, F>> for Quantity<kinds::SpecificEnthalpy, F> {}
impl<F> AcceptsScale<Quantity<kinds::VelocitySquared, F>>
    for Quantity<kinds::SpecificInternalEnergy, F>
{
}
impl<F> AcceptsScale<Quantity<kinds::VelocitySquared, F>> for Quantity<kinds::HeatingValue, F> {}
impl<F> AcceptsScale<Quantity<kinds::SpecificHeatCapacity, F>>
    for Quantity<kinds::SpecificEntropy, F>
{
}
impl<F> AcceptsScale<Quantity<kinds::SpecificHeatCapacity, F>>
    for Quantity<kinds::SpecificGasConstant, F>
{
}

impl<Q, S> FromStr for Reading<Q, S>
where
    Q: Coordinate + PrefixedUnit,
    S: StaticUnit + DisplayUnit + ScaleFor<Q::Scalar>,
    Q: AcceptsScale<<S as ScaleFor<Q::Scalar>>::Quantity>,
{
    type Err = ParseQuantityError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (raw, suffix) = split_quantity(text)?;
        let target = Unit::<Q, S>::from_spec(S::SPEC);
        let symbol = target.symbol();
        let value = if suffix == symbol || suffix == normalize_ascii_unit_symbol(&symbol) {
            raw
        } else {
            let source = ParsedUnit::for_quantity::<Q>(suffix)?;
            source.conversion().convert_to(raw, target.conversion())
        };

        let narrowed = Q::Scalar::from_f64(value);
        ReadingError::check(raw, narrowed.to_f64())
            .map_err(|err| ParseQuantityError::new(format!("{err} in {symbol}")))?;
        Ok(target.reading(narrowed))
    }
}

#[cfg(feature = "serde")]
impl<Q, S> serde::Serialize for Reading<Q, S>
where
    Q: Coordinate,
    Q::Scalar: core::fmt::Display,
    S: StaticUnit + DisplayUnit,
{
    fn serialize<T: serde::Serializer>(&self, serializer: T) -> Result<T::Ok, T::Error> {
        if !self.is_finite() {
            return Err(serde::ser::Error::custom("reading must be finite"));
        }

        let symbol = normalize_ascii_unit_symbol(&self.unit().symbol());
        serializer.collect_str(&format_args!("{} {symbol}", self.raw()))
    }
}

#[cfg(feature = "serde")]
impl<'de, Q: super::ReadingQuantity, S> serde::Deserialize<'de> for Reading<Q, S>
where
    Self: FromStr<Err = ParseQuantityError>,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        crate::serde_support::deserialize(deserializer, "reading")
    }
}
