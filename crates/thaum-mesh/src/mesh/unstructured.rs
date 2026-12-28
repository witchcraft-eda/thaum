//! Validated unstructured finite-element [`Mesh`] container and geometric queries.

use alloc::vec::Vec;
use core::fmt;

use thaum::f64::{Area, Length, Volume};
use thaum::{Accumulator, Coordinate, Float, Magnitude, Vector};
use thaum_geometry::Point3;

use super::geometry::{
    cross3, has_duplicate_indices, hex_volume_si, norm3, point_from_si, point_si, quad_area_si,
    segment_length_si, sub3, tet_signed_volume_si, triangle_area_si,
};
use super::types::{
    BoundaryFace, BoundaryTag, BoundaryVertices, Cell, CellVertices, MeshError, RegionId,
};

/// Validated 1D/2D/3D finite-element mesh whose vertices live in static coordinate frame `F`.
///
/// Every vertex is stored as a framed [`Point3`] carrying SI [`Length`] coordinates. All cells
/// are validated at construction to reference finite, in-bounds, distinct vertices and have
/// strictly positive non-degenerate length, area, or volume.
pub struct Mesh<F> {
    pub(super) vertices: Vec<Point3<F>>,
    pub(super) cells: Vec<Cell>,
    pub(super) boundary_faces: Vec<BoundaryFace>,
}

impl<F> Clone for Mesh<F> {
    fn clone(&self) -> Self {
        Self {
            vertices: self.vertices.clone(),
            cells: self.cells.clone(),
            boundary_faces: self.boundary_faces.clone(),
        }
    }
}

impl<F> fmt::Debug for Mesh<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Mesh")
            .field("vertices", &self.vertices)
            .field("cells", &self.cells)
            .field("boundary_faces", &self.boundary_faces)
            .finish()
    }
}

impl<F> PartialEq for Mesh<F> {
    fn eq(&self, other: &Self) -> bool {
        self.vertices == other.vertices
            && self.cells == other.cells
            && self.boundary_faces == other.boundary_faces
    }
}

impl<F> Mesh<F> {
    /// Construct and validate a mesh from vertices, cells, and optional boundary faces.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`MeshError::EmptyMesh`] if `vertices` or `cells` is empty,
    /// - [`MeshError::NonFiniteCoordinate`] if any vertex contains `NaN` or infinite coordinates,
    /// - [`MeshError::InvalidVertexIndex`] if any cell or boundary face references an out-of-range
    ///   vertex,
    /// - [`MeshError::DuplicateCellVertex`] if any cell or boundary face repeats a vertex index,
    /// - [`MeshError::DegenerateCell`] if any cell has zero, inverted, or numerically singular
    ///   measure.
    pub fn new(
        vertices: Vec<Point3<F>>,
        cells: Vec<Cell>,
        boundary_faces: Vec<BoundaryFace>,
    ) -> Result<Self, MeshError> {
        if vertices.is_empty() || cells.is_empty() {
            return Err(MeshError::EmptyMesh);
        }

        if vertices.iter().any(|v| !v.coordinates().is_finite()) {
            return Err(MeshError::NonFiniteCoordinate);
        }

        let vertex_count = vertices.len();

        for (cell_index, cell) in cells.iter().enumerate() {
            let indices = cell.vertex_indices();

            for &index in indices {
                if index >= vertex_count {
                    return Err(MeshError::InvalidVertexIndex {
                        index,
                        vertex_count,
                    });
                }
            }

            if has_duplicate_indices(indices) {
                return Err(MeshError::DuplicateCellVertex);
            }

            let valid = match cell.vertices {
                CellVertices::Segment([a, b]) => {
                    segment_length_si(point_si(vertices[a]), point_si(vertices[b])).is_some()
                }
                CellVertices::Triangle([a, b, c]) => triangle_area_si(
                    point_si(vertices[a]),
                    point_si(vertices[b]),
                    point_si(vertices[c]),
                )
                .is_some(),
                CellVertices::Quad([a, b, c, d]) => quad_area_si(
                    point_si(vertices[a]),
                    point_si(vertices[b]),
                    point_si(vertices[c]),
                    point_si(vertices[d]),
                )
                .is_some(),
                CellVertices::Tetrahedron([a, b, c, d]) => tet_signed_volume_si(
                    point_si(vertices[a]),
                    point_si(vertices[b]),
                    point_si(vertices[c]),
                    point_si(vertices[d]),
                )
                .is_some(),
                CellVertices::Hexahedron(idx) => hex_volume_si(&vertices, idx).is_some(),
            };

            if !valid {
                return Err(MeshError::DegenerateCell { cell_index });
            }
        }

        for face in &boundary_faces {
            let indices = face.vertex_indices();

            for &index in indices {
                if index >= vertex_count {
                    return Err(MeshError::InvalidVertexIndex {
                        index,
                        vertex_count,
                    });
                }
            }

            if has_duplicate_indices(indices) {
                return Err(MeshError::DuplicateCellVertex);
            }
        }

        Ok(Self {
            vertices,
            cells,
            boundary_faces,
        })
    }

    /// Borrow the slice of framed vertex coordinates.
    #[inline]
    pub fn vertices(&self) -> &[Point3<F>] {
        &self.vertices
    }

    /// Borrow the slice of mesh cells.
    #[inline]
    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }

    /// Borrow the slice of tagged boundary entities.
    #[inline]
    pub fn boundary_faces(&self) -> &[BoundaryFace] {
        &self.boundary_faces
    }

    /// Total number of vertices in the mesh.
    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Total number of cells in the mesh.
    #[inline]
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Physical length of a 1D [`CellKind::Segment`](super::CellKind::Segment) cell.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidCellIndex`] if `cell_idx` is out of bounds,
    /// [`MeshError::UnsupportedCellKind`] if the cell is not a segment, or
    /// [`MeshError::DegenerateCell`] if its length is not finite and positive.
    pub fn cell_length(&self, cell_idx: usize) -> Result<Length, MeshError> {
        let cell = self.cell_at(cell_idx)?;

        match cell.vertices {
            CellVertices::Segment([a, b]) => {
                let len = segment_length_si(point_si(self.vertices[a]), point_si(self.vertices[b]))
                    .ok_or(MeshError::DegenerateCell {
                        cell_index: cell_idx,
                    })?;

                Ok(Length::from_si(len))
            }
            _ => Err(MeshError::UnsupportedCellKind {
                expected: "Segment",
                actual: cell.kind(),
            }),
        }
    }

    /// Physical area of a 2D [`CellKind::Triangle`](super::CellKind::Triangle) or
    /// [`CellKind::Quad`](super::CellKind::Quad) cell.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidCellIndex`] if `cell_idx` is out of bounds,
    /// [`MeshError::UnsupportedCellKind`] if the cell is not a triangle or quad, or
    /// [`MeshError::DegenerateCell`] if its area is not finite and positive.
    pub fn cell_area(&self, cell_idx: usize) -> Result<Area, MeshError> {
        let cell = self.cell_at(cell_idx)?;

        let area = match cell.vertices {
            CellVertices::Triangle([a, b, c]) => triangle_area_si(
                point_si(self.vertices[a]),
                point_si(self.vertices[b]),
                point_si(self.vertices[c]),
            ),
            CellVertices::Quad([a, b, c, d]) => quad_area_si(
                point_si(self.vertices[a]),
                point_si(self.vertices[b]),
                point_si(self.vertices[c]),
                point_si(self.vertices[d]),
            ),
            _ => {
                return Err(MeshError::UnsupportedCellKind {
                    expected: "Triangle or Quad",
                    actual: cell.kind(),
                });
            }
        }
        .ok_or(MeshError::DegenerateCell {
            cell_index: cell_idx,
        })?;

        Ok(Area::from_si(area))
    }

    /// Physical volume of a 3D [`CellKind::Tetrahedron`](super::CellKind::Tetrahedron) or
    /// [`CellKind::Hexahedron`](super::CellKind::Hexahedron) cell.
    ///
    /// Tetrahedral volume is computed as `|(v1 - v0) · ((v2 - v0) × (v3 - v0))| / 6`.
    /// Hexahedral volume is computed by exact 6-tetrahedron Kuhn decomposition.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidCellIndex`] if `cell_idx` is out of bounds,
    /// [`MeshError::UnsupportedCellKind`] if the cell is not a tetrahedron or hexahedron, or
    /// [`MeshError::DegenerateCell`] if its volume is not finite and positive.
    pub fn cell_volume(&self, cell_idx: usize) -> Result<Volume, MeshError> {
        let cell = self.cell_at(cell_idx)?;

        let volume = match cell.vertices {
            CellVertices::Tetrahedron([a, b, c, d]) => tet_signed_volume_si(
                point_si(self.vertices[a]),
                point_si(self.vertices[b]),
                point_si(self.vertices[c]),
                point_si(self.vertices[d]),
            )
            .map(Magnitude::abs),
            CellVertices::Hexahedron(idx) => hex_volume_si(&self.vertices, idx),
            _ => {
                return Err(MeshError::UnsupportedCellKind {
                    expected: "Tetrahedron or Hexahedron",
                    actual: cell.kind(),
                });
            }
        }
        .ok_or(MeshError::DegenerateCell {
            cell_index: cell_idx,
        })?;

        Ok(Volume::from_si(volume))
    }

    /// Geometric centroid of cell `cell_idx` in frame `F`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidCellIndex`] if `cell_idx` is out of bounds.
    pub fn cell_centroid(&self, cell_idx: usize) -> Result<Point3<F>, MeshError> {
        let cell = self.cell_at(cell_idx)?;

        let coords = match cell.vertices {
            CellVertices::Segment([a, b]) => {
                let pa = point_si(self.vertices[a]);
                let pb = point_si(self.vertices[b]);
                [
                    f64::midpoint(pa[0], pb[0]),
                    f64::midpoint(pa[1], pb[1]),
                    f64::midpoint(pa[2], pb[2]),
                ]
            }
            _ => self.average_vertex_coords(cell.vertex_indices()),
        };

        Ok(point_from_si(coords))
    }

    /// Total physical length summed across all 1D [`CellKind::Segment`](super::CellKind::Segment)
    /// cells using Neumaier compensated summation.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::UnsupportedCellKind`] if any cell is not a segment.
    pub fn total_length(&self) -> Result<Length, MeshError> {
        let mut total = Accumulator::<Length>::new();

        for idx in 0..self.cells.len() {
            total.add(self.cell_length(idx)?);
        }

        Ok(total.total())
    }

    /// Total physical area summed across all 2D cells using Neumaier compensated summation.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::UnsupportedCellKind`] if any cell is not a triangle or quad.
    pub fn total_area(&self) -> Result<Area, MeshError> {
        let mut total = Accumulator::<Area>::new();

        for idx in 0..self.cells.len() {
            total.add(self.cell_area(idx)?);
        }

        Ok(total.total())
    }

    /// Total physical volume summed across all 3D cells using Neumaier compensated summation.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::UnsupportedCellKind`] if any cell is not a tetrahedron or hexahedron.
    pub fn total_volume(&self) -> Result<Volume, MeshError> {
        let mut total = Accumulator::<Volume>::new();

        for idx in 0..self.cells.len() {
            total.add(self.cell_volume(idx)?);
        }

        Ok(total.total())
    }

    /// Axis-aligned bounding box `(min_corner, max_corner)` over all mesh vertices in frame `F`.
    pub fn bounding_box(&self) -> Option<(Point3<F>, Point3<F>)> {
        let first = *self.vertices.first()?;
        let mut min_c = point_si(first);
        let mut max_c = min_c;

        for &vertex in &self.vertices[1..] {
            let p = point_si(vertex);

            for axis in 0..3 {
                min_c[axis] = Float::min(min_c[axis], p[axis]);
                max_c[axis] = Float::max(max_c[axis], p[axis]);
            }
        }

        Some((point_from_si(min_c), point_from_si(max_c)))
    }

    /// Iterate over `(cell_index, &Cell)` pairs belonging to `region`.
    pub fn cells_in_region(&self, region: RegionId) -> impl Iterator<Item = (usize, &Cell)> {
        self.cells
            .iter()
            .enumerate()
            .filter(move |(_, cell)| cell.region == region)
    }

    /// Iterate over `(face_index, &BoundaryFace)` pairs carrying `tag`.
    pub fn boundary_faces_with_tag(
        &self,
        tag: BoundaryTag,
    ) -> impl Iterator<Item = (usize, &BoundaryFace)> {
        self.boundary_faces
            .iter()
            .enumerate()
            .filter(move |(_, face)| face.tag == tag)
    }

    /// Area of a 2D boundary face (`Triangle` or `Quad`), or `None` for 0D/1D or out-of-bounds
    /// boundary entities.
    pub fn boundary_face_area(&self, face_idx: usize) -> Option<Area> {
        let face = self.boundary_faces.get(face_idx)?;

        let area = match face.vertices {
            BoundaryVertices::Triangle([a, b, c]) => triangle_area_si(
                point_si(self.vertices[a]),
                point_si(self.vertices[b]),
                point_si(self.vertices[c]),
            )?,
            BoundaryVertices::Quad([a, b, c, d]) => quad_area_si(
                point_si(self.vertices[a]),
                point_si(self.vertices[b]),
                point_si(self.vertices[c]),
                point_si(self.vertices[d]),
            )?,
            BoundaryVertices::Point(_) | BoundaryVertices::Edge(_) => return None,
        };

        Some(Area::from_si(area))
    }

    /// Right-handed unit normal of a 2D boundary face (`Triangle` or `Quad`) in frame `F`, or
    /// `None` for 0D/1D, degenerate, or out-of-bounds boundary entities.
    pub fn boundary_face_unit_normal(&self, face_idx: usize) -> Option<Vector<f64, 3, F>> {
        let face = self.boundary_faces.get(face_idx)?;

        let normal = match face.vertices {
            BoundaryVertices::Triangle([a, b, c]) => {
                let pa = point_si(self.vertices[a]);
                let pb = point_si(self.vertices[b]);
                let pc = point_si(self.vertices[c]);
                cross3(sub3(pb, pa), sub3(pc, pa))
            }
            BoundaryVertices::Quad([a, b, c, d]) => {
                let pa = point_si(self.vertices[a]);
                let pb = point_si(self.vertices[b]);
                let pc = point_si(self.vertices[c]);
                let pd = point_si(self.vertices[d]);
                let c1 = cross3(sub3(pb, pa), sub3(pc, pa));
                let c2 = cross3(sub3(pc, pa), sub3(pd, pa));
                [c1[0] + c2[0], c1[1] + c2[1], c1[2] + c2[2]]
            }
            BoundaryVertices::Point(_) | BoundaryVertices::Edge(_) => return None,
        };

        let norm = norm3(normal);

        if !norm.is_finite() || norm <= 0.0 {
            return None;
        }

        Some(Vector::from_array(normal.map(|v| v / norm)).assert_frame())
    }

    /// Geometric centroid of a boundary entity in frame `F`, or `None` if `face_idx` is out of
    /// bounds.
    pub fn boundary_face_centroid(&self, face_idx: usize) -> Option<Point3<F>> {
        let face = self.boundary_faces.get(face_idx)?;

        let coords = match face.vertices {
            BoundaryVertices::Point(a) => point_si(self.vertices[a]),
            BoundaryVertices::Edge([a, b]) => {
                let pa = point_si(self.vertices[a]);
                let pb = point_si(self.vertices[b]);
                [
                    f64::midpoint(pa[0], pb[0]),
                    f64::midpoint(pa[1], pb[1]),
                    f64::midpoint(pa[2], pb[2]),
                ]
            }
            _ => self.average_vertex_coords(face.vertex_indices()),
        };

        Some(point_from_si(coords))
    }

    #[inline]
    fn cell_at(&self, cell_idx: usize) -> Result<&Cell, MeshError> {
        self.cells.get(cell_idx).ok_or(MeshError::InvalidCellIndex {
            index: cell_idx,
            cell_count: self.cells.len(),
        })
    }

    fn average_vertex_coords(&self, indices: &[usize]) -> [f64; 3] {
        let mut sum = [0.0_f64; 3];

        for &idx in indices {
            let p = point_si(self.vertices[idx]);
            sum[0] += p[0];
            sum[1] += p[1];
            sum[2] += p[2];
        }

        let inv_n = 1.0 / (indices.len() as f64);
        [sum[0] * inv_n, sum[1] * inv_n, sum[2] * inv_n]
    }
}
