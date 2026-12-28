//! Serde serialization and validated deserialization for staggered Yee-grid field types.

use alloc::vec::Vec;

use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};

use super::{CellScalarField, NodalScalarField, StaggeredEdgeField, StaggeredFaceField};

#[derive(Serialize)]
struct RawScalarGridRef<'a, Q> {
    dims: (usize, usize, usize),
    values: &'a [Q],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawScalarGrid<Q> {
    dims: (usize, usize, usize),
    values: Vec<Q>,
}

#[derive(Serialize)]
struct RawStaggeredRef<'a, Q> {
    grid_dims: (usize, usize, usize),
    x: &'a [Q],
    y: &'a [Q],
    z: &'a [Q],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawStaggered<Q> {
    grid_dims: (usize, usize, usize),
    x: Vec<Q>,
    y: Vec<Q>,
    z: Vec<Q>,
}

impl<Q: Serialize, F> Serialize for NodalScalarField<Q, F> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        RawScalarGridRef {
            dims: self.dims(),
            values: &self.values,
        }
        .serialize(serializer)
    }
}

impl<'de, Q: Deserialize<'de>, F> Deserialize<'de> for NodalScalarField<Q, F> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawScalarGrid::<Q>::deserialize(deserializer)?;

        Self::new(raw.dims.0, raw.dims.1, raw.dims.2, raw.values).map_err(D::Error::custom)
    }
}

impl<Q: Serialize, F> Serialize for CellScalarField<Q, F> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        RawScalarGridRef {
            dims: self.dims(),
            values: &self.values,
        }
        .serialize(serializer)
    }
}

impl<'de, Q: Deserialize<'de>, F> Deserialize<'de> for CellScalarField<Q, F> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawScalarGrid::<Q>::deserialize(deserializer)?;

        Self::new(raw.dims.0, raw.dims.1, raw.dims.2, raw.values).map_err(D::Error::custom)
    }
}

impl<Q: Serialize, F> Serialize for StaggeredEdgeField<Q, F> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        RawStaggeredRef {
            grid_dims: self.grid_dims(),
            x: &self.x,
            y: &self.y,
            z: &self.z,
        }
        .serialize(serializer)
    }
}

impl<'de, Q: Deserialize<'de>, F> Deserialize<'de> for StaggeredEdgeField<Q, F> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawStaggered::<Q>::deserialize(deserializer)?;
        let (nx, ny, nz) = raw.grid_dims;

        Self::new(nx, ny, nz, raw.x, raw.y, raw.z).map_err(D::Error::custom)
    }
}

impl<Q: Serialize, F> Serialize for StaggeredFaceField<Q, F> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        RawStaggeredRef {
            grid_dims: self.grid_dims(),
            x: &self.x,
            y: &self.y,
            z: &self.z,
        }
        .serialize(serializer)
    }
}

impl<'de, Q: Deserialize<'de>, F> Deserialize<'de> for StaggeredFaceField<Q, F> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawStaggered::<Q>::deserialize(deserializer)?;
        let (nx, ny, nz) = raw.grid_dims;

        Self::new(nx, ny, nz, raw.x, raw.y, raw.z).map_err(D::Error::custom)
    }
}
