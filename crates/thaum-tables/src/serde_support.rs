//! Only the source knots and values belong in the file. Rebuild coefficients
//! through the same checked constructors as a table created in memory.
use super::{Axis, BicubicData, BicubicGrid, Curve, CurveData, Data, Error, Grid, Value};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};

impl<X: Value + Serialize, V: Value + Serialize> Serialize for Curve<X, V> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.data().serialize(serializer)
    }
}

impl<'de, X: Value + Deserialize<'de>, V: Value + Deserialize<'de>> Deserialize<'de>
    for Curve<X, V>
{
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        CurveData::deserialize(deserializer)?
            .try_into()
            .map_err(D::Error::custom)
    }
}

impl<A: Serialize, V: Serialize, const N: usize> Serialize for Grid<A, V, N> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.data().serialize(serializer)
    }
}

impl<'de, A: Deserialize<'de>, V: Deserialize<'de>, const N: usize> Deserialize<'de>
    for Grid<A, V, N>
where
    Self: TryFrom<Data<A, V>, Error = Error>,
{
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Data::deserialize(deserializer)?
            .try_into()
            .map_err(D::Error::custom)
    }
}

impl<X: Value + Serialize, Y: Value + Serialize, V: Value + Serialize> Serialize
    for BicubicGrid<X, Y, V>
{
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Ref<'a, X, Y, V> {
            axes: &'a (Axis<X>, Axis<Y>),
            values: &'a [V],
            spline: Option<super::SplineBoundary>,
        }
        let data = self.data();
        Ref {
            axes: &data.axes,
            values: &data.values,
            spline: self.spline_boundary(),
        }
        .serialize(serializer)
    }
}

impl<'de, X: Value + Deserialize<'de>, Y: Value + Deserialize<'de>, V: Value + Deserialize<'de>>
    Deserialize<'de> for BicubicGrid<X, Y, V>
{
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        BicubicData::deserialize(deserializer)?
            .try_into()
            .map_err(D::Error::custom)
    }
}
