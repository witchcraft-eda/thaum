//! Serde serialization and validated deserialization for meshes and structured grids.

use alloc::vec::Vec;

use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};
use thaum::Vector;
use thaum::f64::{Length, Number};
use thaum_geometry::Point3;

use super::{BoundaryFace, Cell, Mesh, StructuredGrid1D, StructuredGrid2D, StructuredGrid3D};

#[inline]
fn point_from_array<F>(coords: [Length; 3]) -> Point3<F> {
    Point3::from_origin_displacement(Vector::from_array(coords).assert_frame())
}

#[derive(Serialize)]
struct RawMeshRef<'a> {
    vertices: Vec<[Length; 3]>,
    cells: &'a [Cell],
    boundary_faces: &'a [BoundaryFace],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMesh {
    vertices: Vec<[Length; 3]>,
    cells: Vec<Cell>,
    boundary_faces: Vec<BoundaryFace>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGrid1D {
    origin: [Length; 3],
    direction: [Number; 3],
    spacing: Length,
    cells: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGrid2D {
    origin: [Length; 3],
    dx: Length,
    dy: Length,
    nx: usize,
    ny: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGrid3D {
    origin: [Length; 3],
    dx: Length,
    dy: Length,
    dz: Length,
    nx: usize,
    ny: usize,
    nz: usize,
}

impl<F> Serialize for Mesh<F> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let vertices = self
            .vertices
            .iter()
            .map(|p| p.coordinates().into_array())
            .collect();

        RawMeshRef {
            vertices,
            cells: &self.cells,
            boundary_faces: &self.boundary_faces,
        }
        .serialize(serializer)
    }
}

impl<'de, F> Deserialize<'de> for Mesh<F> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawMesh::deserialize(deserializer)?;
        let vertices = raw.vertices.into_iter().map(point_from_array).collect();

        Self::new(vertices, raw.cells, raw.boundary_faces).map_err(D::Error::custom)
    }
}

impl<F> Serialize for StructuredGrid1D<F> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        RawGrid1D {
            origin: self.origin.coordinates().into_array(),
            direction: self.unit_direction.map(Number::from),
            spacing: self.spacing,
            cells: self.cells,
        }
        .serialize(serializer)
    }
}

impl<'de, F> Deserialize<'de> for StructuredGrid1D<F> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawGrid1D::deserialize(deserializer)?;
        let origin = point_from_array(raw.origin);
        let direction = Vector::from_array(raw.direction).assert_frame();

        Self::uniform(origin, direction, raw.spacing, raw.cells).map_err(D::Error::custom)
    }
}

impl<F> Serialize for StructuredGrid2D<F> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        RawGrid2D {
            origin: self.origin.coordinates().into_array(),
            dx: self.dx,
            dy: self.dy,
            nx: self.nx,
            ny: self.ny,
        }
        .serialize(serializer)
    }
}

impl<'de, F> Deserialize<'de> for StructuredGrid2D<F> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawGrid2D::deserialize(deserializer)?;
        let origin = point_from_array(raw.origin);

        Self::uniform(origin, raw.dx, raw.dy, raw.nx, raw.ny).map_err(D::Error::custom)
    }
}

impl<F> Serialize for StructuredGrid3D<F> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        RawGrid3D {
            origin: self.origin.coordinates().into_array(),
            dx: self.dx,
            dy: self.dy,
            dz: self.dz,
            nx: self.nx,
            ny: self.ny,
            nz: self.nz,
        }
        .serialize(serializer)
    }
}

impl<'de, F> Deserialize<'de> for StructuredGrid3D<F> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawGrid3D::deserialize(deserializer)?;
        let origin = point_from_array(raw.origin);

        Self::uniform(origin, raw.dx, raw.dy, raw.dz, raw.nx, raw.ny, raw.nz)
            .map_err(D::Error::custom)
    }
}
