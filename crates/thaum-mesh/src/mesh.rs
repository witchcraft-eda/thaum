//! Structured and unstructured 1D/2D/3D finite-element meshes with physical units and frame tags.

use alloc::vec::Vec;
use core::fmt;

use thaum::f64::{Area, Length, Number, Volume};
use thaum::{Accumulator, Coordinate, Float, Magnitude, Vector};
use thaum_geometry::Point3;

/// Scale-invariant relative singularity threshold for cell area and volume validation.
pub(crate) const DEGENERACY_REL_TOL: f64 = 1e-15;

/// Identifier for a physical material or subdomain region in a mesh.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RegionId(pub u32);

/// Identifier for a named boundary surface, edge, or endpoint group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BoundaryTag(pub u32);

/// Topological element family of a mesh [`Cell`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CellKind {
    /// 1D line segment with 2 vertices.
    Segment,
    /// 2D triangle with 3 vertices.
    Triangle,
    /// 2D quadrilateral with 4 vertices in cyclic perimeter order.
    Quad,
    /// 3D tetrahedron with 4 vertices.
    Tetrahedron,
    /// 3D hexahedron with 8 vertices (bottom quad `0..4`, matching top quad `4..8`).
    Hexahedron,
}

/// Stack-allocated vertex connectivity for a mesh [`Cell`].
///
/// Vertex orderings follow standard right-handed finite-element conventions:
/// - `Segment([v0, v1])`: directed from `v0` to `v1`.
/// - `Triangle([v0, v1, v2])`: counter-clockwise in the local surface plane.
/// - `Quad([v0, v1, v2, v3])`: cyclic counter-clockwise around the perimeter.
/// - `Tetrahedron([v0, v1, v2, v3])`: `(v1 - v0) · ((v2 - v0) × (v3 - v0)) > 0` for positive
///   orientation.
/// - `Hexahedron([v0, v1, v2, v3, v4, v5, v6, v7])`: bottom quad `[v0, v1, v2, v3]` (`-z`, CCW
///   viewed from `+z`) followed by matching top quad `[v4, v5, v6, v7]` (`+z`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CellVertices {
    /// 1D segment `[v0, v1]`.
    Segment([usize; 2]),
    /// 2D triangle `[v0, v1, v2]`.
    Triangle([usize; 3]),
    /// 2D quadrilateral `[v0, v1, v2, v3]`.
    Quad([usize; 4]),
    /// 3D tetrahedron `[v0, v1, v2, v3]`.
    Tetrahedron([usize; 4]),
    /// 3D hexahedron `[v0, v1, v2, v3, v4, v5, v6, v7]`.
    Hexahedron([usize; 8]),
}

impl CellVertices {
    /// Topological [`CellKind`] corresponding to this connectivity variant.
    #[inline]
    pub const fn kind(&self) -> CellKind {
        match self {
            Self::Segment(_) => CellKind::Segment,
            Self::Triangle(_) => CellKind::Triangle,
            Self::Quad(_) => CellKind::Quad,
            Self::Tetrahedron(_) => CellKind::Tetrahedron,
            Self::Hexahedron(_) => CellKind::Hexahedron,
        }
    }

    /// Borrow the vertex indices as a contiguous slice.
    #[inline]
    pub const fn as_slice(&self) -> &[usize] {
        match self {
            Self::Segment(v) => v,
            Self::Triangle(v) => v,
            Self::Quad(v) => v,
            Self::Tetrahedron(v) => v,
            Self::Hexahedron(v) => v,
        }
    }

    /// Number of vertices referenced by this cell.
    #[inline]
    pub const fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Always `false`, as every cell variant has at least two vertices.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }
}

/// A single finite-element cell referencing vertices in a [`Mesh`], tagged with a [`RegionId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cell {
    /// Vertex connectivity defining this cell.
    pub vertices: CellVertices,
    /// Physical region or material subdomain identifier.
    pub region: RegionId,
}

impl Cell {
    /// Construct a cell from explicit connectivity and a region tag.
    #[inline]
    pub const fn new(vertices: CellVertices, region: RegionId) -> Self {
        Self { vertices, region }
    }

    /// Construct a 1D segment cell.
    #[inline]
    pub const fn segment(vertices: [usize; 2], region: RegionId) -> Self {
        Self::new(CellVertices::Segment(vertices), region)
    }

    /// Construct a 2D triangular cell.
    #[inline]
    pub const fn triangle(vertices: [usize; 3], region: RegionId) -> Self {
        Self::new(CellVertices::Triangle(vertices), region)
    }

    /// Construct a 2D quadrilateral cell.
    #[inline]
    pub const fn quad(vertices: [usize; 4], region: RegionId) -> Self {
        Self::new(CellVertices::Quad(vertices), region)
    }

    /// Construct a 3D tetrahedral cell.
    #[inline]
    pub const fn tetrahedron(vertices: [usize; 4], region: RegionId) -> Self {
        Self::new(CellVertices::Tetrahedron(vertices), region)
    }

    /// Construct a 3D hexahedral cell.
    #[inline]
    pub const fn hexahedron(vertices: [usize; 8], region: RegionId) -> Self {
        Self::new(CellVertices::Hexahedron(vertices), region)
    }

    /// Topological element family of this cell.
    #[inline]
    pub const fn kind(&self) -> CellKind {
        self.vertices.kind()
    }

    /// Borrow the vertex indices referenced by this cell.
    #[inline]
    pub const fn vertex_indices(&self) -> &[usize] {
        self.vertices.as_slice()
    }

    /// Material or subdomain region identifier of this cell.
    #[inline]
    pub const fn region(&self) -> RegionId {
        self.region
    }
}

/// Stack-allocated vertex connectivity for a mesh boundary entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BoundaryVertices {
    /// 0D boundary vertex (endpoint of a 1D mesh).
    Point(usize),
    /// 1D boundary edge (side of a 2D mesh).
    Edge([usize; 2]),
    /// 2D triangular boundary face (outward-oriented face of a 3D tetrahedral mesh).
    Triangle([usize; 3]),
    /// 2D quadrilateral boundary face (outward-oriented face of a 3D hexahedral mesh).
    Quad([usize; 4]),
}

impl BoundaryVertices {
    /// Borrow the vertex indices as a contiguous slice.
    #[inline]
    pub const fn as_slice(&self) -> &[usize] {
        match self {
            Self::Point(v) => core::slice::from_ref(v),
            Self::Edge(v) => v,
            Self::Triangle(v) => v,
            Self::Quad(v) => v,
        }
    }

    /// Number of vertices referenced by this boundary entity.
    #[inline]
    pub const fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Always `false`, as every boundary entity references at least one vertex.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }
}

/// A tagged boundary entity (point, edge, triangle, or quad) referencing mesh vertices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BoundaryFace {
    /// Vertex connectivity defining this boundary entity.
    pub vertices: BoundaryVertices,
    /// Boundary condition group tag.
    pub tag: BoundaryTag,
}

impl BoundaryFace {
    /// Construct a boundary entity from explicit connectivity and a tag.
    #[inline]
    pub const fn new(vertices: BoundaryVertices, tag: BoundaryTag) -> Self {
        Self { vertices, tag }
    }

    /// Construct a 0D point boundary entity.
    #[inline]
    pub const fn point(vertex: usize, tag: BoundaryTag) -> Self {
        Self::new(BoundaryVertices::Point(vertex), tag)
    }

    /// Construct a 1D edge boundary entity.
    #[inline]
    pub const fn edge(vertices: [usize; 2], tag: BoundaryTag) -> Self {
        Self::new(BoundaryVertices::Edge(vertices), tag)
    }

    /// Construct a 2D triangular boundary face.
    #[inline]
    pub const fn triangle(vertices: [usize; 3], tag: BoundaryTag) -> Self {
        Self::new(BoundaryVertices::Triangle(vertices), tag)
    }

    /// Construct a 2D quadrilateral boundary face.
    #[inline]
    pub const fn quad(vertices: [usize; 4], tag: BoundaryTag) -> Self {
        Self::new(BoundaryVertices::Quad(vertices), tag)
    }

    /// Borrow the vertex indices referenced by this boundary entity.
    #[inline]
    pub const fn vertex_indices(&self) -> &[usize] {
        self.vertices.as_slice()
    }

    /// Boundary condition group tag.
    #[inline]
    pub const fn tag(&self) -> BoundaryTag {
        self.tag
    }
}

/// Errors returned when constructing or querying meshes and discrete differential operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MeshError {
    /// A mesh was constructed with no vertices or no cells.
    #[error("mesh must contain at least one vertex and one cell")]
    EmptyMesh,
    /// A cell or boundary face referenced a vertex index outside the vertex array.
    #[error("vertex index {index} out of bounds for mesh with {vertex_count} vertices")]
    InvalidVertexIndex {
        /// Out-of-bounds vertex index.
        index: usize,
        /// Total number of vertices in the mesh.
        vertex_count: usize,
    },
    /// A query referenced a cell index outside the cell array.
    #[error("cell index {index} out of bounds for mesh with {cell_count} cells")]
    InvalidCellIndex {
        /// Out-of-bounds cell index.
        index: usize,
        /// Total number of cells in the mesh.
        cell_count: usize,
    },
    /// A cell or boundary face listed the same vertex index more than once.
    #[error("cell contains duplicate vertex indices")]
    DuplicateCellVertex,
    /// A vertex coordinate, grid origin, or input field entry was `NaN` or infinite.
    #[error("non-finite coordinate or field value")]
    NonFiniteCoordinate,
    /// A cell had zero, inverted, or numerically singular length, area, or volume.
    #[error("degenerate cell at index {cell_index}")]
    DegenerateCell {
        /// Index of the degenerate cell.
        cell_index: usize,
    },
    /// Structured grid dimensions or axis direction were invalid.
    #[error("invalid structured grid dimensions or axis")]
    InvalidGridDimensions,
    /// An input field slice length did not match the target mesh entity count.
    #[error("field length mismatch: expected {expected}, got {actual}")]
    FieldLengthMismatch {
        /// Expected number of field entries.
        expected: usize,
        /// Actual number of field entries supplied.
        actual: usize,
    },
    /// An operation required a specific cell kind that did not match the cell encountered.
    #[error("unsupported cell kind: expected {expected}, got {actual:?}")]
    UnsupportedCellKind {
        /// Description of the expected cell kind(s).
        expected: &'static str,
        /// Actual cell kind encountered.
        actual: CellKind,
    },
    /// Structured grid spacing was zero, negative, or non-finite.
    #[error("grid spacing must be finite and strictly positive")]
    NonPositiveSpacing,
}

#[inline]
pub(crate) fn point_si<F>(point: Point3<F>) -> [f64; 3] {
    point.coordinates().into_array().map(Coordinate::into_si)
}

#[inline]
pub(crate) fn point_from_si<F>(coords: [f64; 3]) -> Point3<F> {
    let displacement = Vector::from_array(coords.map(Length::from_si)).assert_frame();
    Point3::from_origin_displacement(displacement)
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn norm3(v: [f64; 3]) -> f64 {
    Float::hypot(Float::hypot(v[0], v[1]), v[2])
}

/// Conforming Kuhn / Freudenthal 6-tetrahedron decomposition of a right-handed hexahedron.
///
/// Every sub-tetrahedron has positive Jacobian orientation when the parent hexahedron is
/// right-handed, and every opposite pair of cube faces shares the same face diagonal so
/// adjacent grid cubes match conformally across all interior faces.
#[inline]
pub(crate) const fn hex_kuhn_tets(v: [usize; 8]) -> [[usize; 4]; 6] {
    [
        [v[0], v[1], v[2], v[6]],
        [v[0], v[1], v[6], v[5]],
        [v[0], v[3], v[6], v[2]],
        [v[0], v[3], v[7], v[6]],
        [v[0], v[4], v[5], v[6]],
        [v[0], v[4], v[6], v[7]],
    ]
}

fn has_duplicate_indices(indices: &[usize]) -> bool {
    for (i, &first) in indices.iter().enumerate() {
        if indices[i + 1..].contains(&first) {
            return true;
        }
    }

    false
}

fn segment_length_si(p0: [f64; 3], p1: [f64; 3]) -> Option<f64> {
    let length = norm3(sub3(p1, p0));

    if length.is_finite() && length > 0.0 {
        Some(length)
    } else {
        None
    }
}

pub(crate) fn triangle_area_si(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> Option<f64> {
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let double_area = norm3(cross3(e1, e2));
    let scale = norm3(e1) * norm3(e2);

    if double_area.is_finite() && scale > 0.0 && double_area > DEGENERACY_REL_TOL * scale {
        Some(0.5 * double_area)
    } else {
        None
    }
}

fn quad_area_si(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]) -> Option<f64> {
    let e01 = sub3(p1, p0);
    let e02 = sub3(p2, p0);
    let e03 = sub3(p3, p0);
    let c1 = cross3(e01, e02);
    let c2 = cross3(e02, e03);
    let n1 = norm3(c1);
    let n2 = norm3(c2);
    let s1 = norm3(e01) * norm3(e02);
    let s2 = norm3(e02) * norm3(e03);

    if dot3(c1, c2) > 0.0
        && n1.is_finite()
        && n2.is_finite()
        && s1 > 0.0
        && s2 > 0.0
        && n1 > DEGENERACY_REL_TOL * s1
        && n2 > DEGENERACY_REL_TOL * s2
    {
        return Some(f64::midpoint(n1, n2));
    }

    let e12 = sub3(p2, p1);
    let e13 = sub3(p3, p1);
    let e10 = sub3(p0, p1);
    let d1 = cross3(e12, e13);
    let d2 = cross3(e13, e10);
    let m1 = norm3(d1);
    let m2 = norm3(d2);
    let t1 = norm3(e12) * norm3(e13);
    let t2 = norm3(e13) * norm3(e10);

    if dot3(d1, d2) > 0.0
        && m1.is_finite()
        && m2.is_finite()
        && t1 > 0.0
        && t2 > 0.0
        && m1 > DEGENERACY_REL_TOL * t1
        && m2 > DEGENERACY_REL_TOL * t2
    {
        return Some(f64::midpoint(m1, m2));
    }

    None
}

pub(crate) fn tet_signed_volume_si(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    p3: [f64; 3],
) -> Option<f64> {
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let e3 = sub3(p3, p0);
    let det6 = dot3(e1, cross3(e2, e3));
    let scale = norm3(e1) * norm3(e2) * norm3(e3);

    if det6.is_finite() && scale > 0.0 && Magnitude::abs(det6) > DEGENERACY_REL_TOL * scale {
        Some(det6 / 6.0)
    } else {
        None
    }
}

fn hex_volume_si<F>(vertices: &[Point3<F>], indices: [usize; 8]) -> Option<f64> {
    let mut signed_sum = 0.0_f64;
    let mut expected_positive: Option<bool> = None;

    for [a, b, c, d] in hex_kuhn_tets(indices) {
        let vol = tet_signed_volume_si(
            point_si(vertices[a]),
            point_si(vertices[b]),
            point_si(vertices[c]),
            point_si(vertices[d]),
        )?;

        let positive = vol > 0.0;

        match expected_positive {
            Some(expected) if positive != expected => return None,
            None => expected_positive = Some(positive),
            Some(_) => {}
        }

        signed_sum += vol;
    }

    let volume = Magnitude::abs(signed_sum);

    if volume.is_finite() && volume > 0.0 {
        Some(volume)
    } else {
        None
    }
}

/// Validated 1D/2D/3D finite-element mesh whose vertices live in static coordinate frame `F`.
///
/// Every vertex is stored as a framed [`Point3`] carrying SI [`Length`] coordinates. All cells
/// are validated at construction to reference finite, in-bounds, distinct vertices and have
/// strictly positive non-degenerate length, area, or volume.
pub struct Mesh<F> {
    vertices: Vec<Point3<F>>,
    cells: Vec<Cell>,
    boundary_faces: Vec<BoundaryFace>,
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

    /// Physical length of a 1D [`CellKind::Segment`] cell.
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

    /// Physical area of a 2D [`CellKind::Triangle`] or [`CellKind::Quad`] cell.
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

    /// Physical volume of a 3D [`CellKind::Tetrahedron`] or [`CellKind::Hexahedron`] cell.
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

    /// Total physical length summed across all 1D [`CellKind::Segment`] cells using Neumaier
    /// compensated summation.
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

/// Uniform 1D structured grid along a direction in frame `F`.
pub struct StructuredGrid1D<F> {
    origin: Point3<F>,
    unit_direction: [f64; 3],
    spacing: Length,
    cells: usize,
}

impl<F> Copy for StructuredGrid1D<F> {}

impl<F> Clone for StructuredGrid1D<F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F> fmt::Debug for StructuredGrid1D<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StructuredGrid1D")
            .field("origin", &self.origin)
            .field("unit_direction", &self.unit_direction)
            .field("spacing", &self.spacing)
            .field("cells", &self.cells)
            .finish()
    }
}

impl<F> PartialEq for StructuredGrid1D<F> {
    fn eq(&self, other: &Self) -> bool {
        self.origin == other.origin
            && self.unit_direction == other.unit_direction
            && self.spacing == other.spacing
            && self.cells == other.cells
    }
}

impl<F> StructuredGrid1D<F> {
    /// Construct a uniform 1D grid starting at `origin`, stepping along normalized `direction`
    /// with physical step `spacing` for `cells` segments.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if `origin`, `direction`, or the far endpoint
    /// is non-finite, [`MeshError::NonPositiveSpacing`] if `spacing` is not finite and strictly
    /// positive, or [`MeshError::InvalidGridDimensions`] if `direction` has zero norm or `cells`
    /// is zero.
    pub fn uniform(
        origin: Point3<F>,
        direction: Vector<Number, 3, F>,
        spacing: Length,
        cells: usize,
    ) -> Result<Self, MeshError> {
        if !origin.coordinates().is_finite() || !direction.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        let dir = direction.into_array().map(Coordinate::into_si);
        let dir_norm = norm3(dir);

        if !dir_norm.is_finite() || dir_norm <= 0.0 {
            return Err(MeshError::InvalidGridDimensions);
        }

        let step = spacing.into_si();

        if !step.is_finite() || step <= 0.0 {
            return Err(MeshError::NonPositiveSpacing);
        }

        if cells == 0 || cells.checked_add(1).is_none() {
            return Err(MeshError::InvalidGridDimensions);
        }

        let unit_direction = dir.map(|c| c / dir_norm);
        let orig = point_si(origin);
        let total = (cells as f64) * step;

        for axis in 0..3 {
            if !(orig[axis] + total * unit_direction[axis]).is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }
        }

        Ok(Self {
            origin,
            unit_direction,
            spacing,
            cells,
        })
    }

    /// Construct a uniform 1D grid aligned with the `+x` axis of frame `F`.
    ///
    /// # Errors
    ///
    /// Returns the same [`MeshError`] variants as [`Self::uniform`].
    pub fn from_axis(origin: Point3<F>, dx: Length, nx: usize) -> Result<Self, MeshError> {
        let x_axis = Vector::from_array([1.0, 0.0, 0.0].map(Number::from)).assert_frame();

        Self::uniform(origin, x_axis, dx, nx)
    }

    /// Starting vertex coordinate of the 1D grid.
    #[inline]
    pub fn origin(&self) -> Point3<F> {
        self.origin
    }

    /// Normalized axis direction vector in frame `F`.
    #[inline]
    pub fn direction(&self) -> Vector<Number, 3, F> {
        Vector::from_array(self.unit_direction.map(Number::from)).assert_frame()
    }

    /// Uniform physical segment spacing.
    #[inline]
    pub fn spacing(&self) -> Length {
        self.spacing
    }

    /// Number of 1D segments.
    #[inline]
    pub fn cells(&self) -> usize {
        self.cells
    }

    /// Coordinate of vertex `i` (`0 <= i <= cells`).
    ///
    /// # Panics
    ///
    /// Panics if `i > self.cells()`.
    pub fn vertex_point(&self, i: usize) -> Point3<F> {
        assert!(i <= self.cells, "vertex index {i} exceeds {}", self.cells);

        let orig = point_si(self.origin);
        let dist = (i as f64) * self.spacing.into_si();

        point_from_si([
            orig[0] + dist * self.unit_direction[0],
            orig[1] + dist * self.unit_direction[1],
            orig[2] + dist * self.unit_direction[2],
        ])
    }

    /// Center coordinate of segment `i` (`0 <= i < cells`).
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.cells()`.
    pub fn cell_center(&self, i: usize) -> Point3<F> {
        assert!(
            i < self.cells,
            "cell index {i} out of bounds {}",
            self.cells
        );

        let orig = point_si(self.origin);
        let dist = (i as f64 + 0.5) * self.spacing.into_si();

        point_from_si([
            orig[0] + dist * self.unit_direction[0],
            orig[1] + dist * self.unit_direction[1],
            orig[2] + dist * self.unit_direction[2],
        ])
    }

    /// Materialize this 1D grid as a [`Mesh`] of [`CellKind::Segment`] cells with endpoint
    /// boundary tags `BoundaryTag(0)` (start) and `BoundaryTag(1)` (end).
    pub fn into_mesh(&self, region: RegionId) -> Mesh<F> {
        let mut vertices = Vec::with_capacity(self.cells + 1);

        for i in 0..=self.cells {
            vertices.push(self.vertex_point(i));
        }

        let mut cells = Vec::with_capacity(self.cells);

        for i in 0..self.cells {
            cells.push(Cell::segment([i, i + 1], region));
        }

        let boundary_faces = alloc::vec![
            BoundaryFace::point(0, BoundaryTag(0)),
            BoundaryFace::point(self.cells, BoundaryTag(1)),
        ];

        Mesh {
            vertices,
            cells,
            boundary_faces,
        }
    }
}

/// Uniform 2D rectilinear grid lying in the XY plane at `origin`'s `z` coordinate in frame `F`.
pub struct StructuredGrid2D<F> {
    origin: Point3<F>,
    dx: Length,
    dy: Length,
    nx: usize,
    ny: usize,
}

impl<F> Copy for StructuredGrid2D<F> {}

impl<F> Clone for StructuredGrid2D<F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F> fmt::Debug for StructuredGrid2D<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StructuredGrid2D")
            .field("origin", &self.origin)
            .field("dx", &self.dx)
            .field("dy", &self.dy)
            .field("nx", &self.nx)
            .field("ny", &self.ny)
            .finish()
    }
}

impl<F> PartialEq for StructuredGrid2D<F> {
    fn eq(&self, other: &Self) -> bool {
        self.origin == other.origin
            && self.dx == other.dx
            && self.dy == other.dy
            && self.nx == other.nx
            && self.ny == other.ny
    }
}

impl<F> StructuredGrid2D<F> {
    /// Construct a uniform 2D grid with spacings `(dx, dy)` and cell counts `(nx, ny)`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if `origin` or the far corner is non-finite,
    /// [`MeshError::NonPositiveSpacing`] if `dx` or `dy` is not finite and strictly positive, or
    /// [`MeshError::InvalidGridDimensions`] if `nx` or `ny` is zero or causes index overflow.
    pub fn uniform(
        origin: Point3<F>,
        dx: Length,
        dy: Length,
        nx: usize,
        ny: usize,
    ) -> Result<Self, MeshError> {
        if !origin.coordinates().is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        let sx = dx.into_si();
        let sy = dy.into_si();

        if !sx.is_finite() || sx <= 0.0 || !sy.is_finite() || sy <= 0.0 {
            return Err(MeshError::NonPositiveSpacing);
        }

        if nx == 0 || ny == 0 {
            return Err(MeshError::InvalidGridDimensions);
        }

        let vx = nx.checked_add(1).ok_or(MeshError::InvalidGridDimensions)?;
        let vy = ny.checked_add(1).ok_or(MeshError::InvalidGridDimensions)?;
        let _ = vx.checked_mul(vy).ok_or(MeshError::InvalidGridDimensions)?;
        let _ = nx
            .checked_mul(ny)
            .and_then(|c| c.checked_mul(2))
            .ok_or(MeshError::InvalidGridDimensions)?;

        let orig = point_si(origin);

        if !(orig[0] + (nx as f64) * sx).is_finite() || !(orig[1] + (ny as f64) * sy).is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        Ok(Self {
            origin,
            dx,
            dy,
            nx,
            ny,
        })
    }

    /// Lower-left origin corner of the 2D grid.
    #[inline]
    pub fn origin(&self) -> Point3<F> {
        self.origin
    }

    /// Grid spacing along `+x`.
    #[inline]
    pub fn dx(&self) -> Length {
        self.dx
    }

    /// Grid spacing along `+y`.
    #[inline]
    pub fn dy(&self) -> Length {
        self.dy
    }

    /// Number of cells along `x`.
    #[inline]
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Number of cells along `y`.
    #[inline]
    pub fn ny(&self) -> usize {
        self.ny
    }

    /// Linear vertex index for grid vertex `(i, j)` (`0 <= i <= nx`, `0 <= j <= ny`).
    ///
    /// # Panics
    ///
    /// Panics if `i > self.nx()` or `j > self.ny()`.
    #[inline]
    pub fn vertex_index(&self, i: usize, j: usize) -> usize {
        assert!(
            i <= self.nx && j <= self.ny,
            "grid vertex ({i}, {j}) out of bounds ({}, {})",
            self.nx,
            self.ny
        );

        j * (self.nx + 1) + i
    }

    /// Physical position of vertex `(i, j)` in frame `F`.
    ///
    /// # Panics
    ///
    /// Panics if `i > self.nx()` or `j > self.ny()`.
    pub fn vertex_point(&self, i: usize, j: usize) -> Point3<F> {
        assert!(
            i <= self.nx && j <= self.ny,
            "grid vertex ({i}, {j}) out of bounds ({}, {})",
            self.nx,
            self.ny
        );

        let orig = point_si(self.origin);

        point_from_si([
            orig[0] + (i as f64) * self.dx.into_si(),
            orig[1] + (j as f64) * self.dy.into_si(),
            orig[2],
        ])
    }

    /// Physical center of cell `(i, j)` in frame `F`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.nx()` or `j >= self.ny()`.
    pub fn cell_center(&self, i: usize, j: usize) -> Point3<F> {
        assert!(
            i < self.nx && j < self.ny,
            "grid cell ({i}, {j}) out of bounds ({}, {})",
            self.nx,
            self.ny
        );

        let orig = point_si(self.origin);

        point_from_si([
            orig[0] + (i as f64 + 0.5) * self.dx.into_si(),
            orig[1] + (j as f64 + 0.5) * self.dy.into_si(),
            orig[2],
        ])
    }

    /// Materialize this grid as a [`Mesh`] of [`CellKind::Quad`] cells with 4 boundary edge tags:
    /// `0` (`-x`), `1` (`+x`), `2` (`-y`), `3` (`+y`).
    pub fn into_quad_mesh(&self, region: RegionId) -> Mesh<F> {
        let vertices = self.build_vertices();
        let mut cells = Vec::with_capacity(self.nx * self.ny);

        for j in 0..self.ny {
            for i in 0..self.nx {
                let v00 = self.vertex_index(i, j);
                let v10 = self.vertex_index(i + 1, j);
                let v11 = self.vertex_index(i + 1, j + 1);
                let v01 = self.vertex_index(i, j + 1);
                cells.push(Cell::quad([v00, v10, v11, v01], region));
            }
        }

        let boundary_faces = self.build_boundary_edges();

        Mesh {
            vertices,
            cells,
            boundary_faces,
        }
    }

    /// Materialize this grid as a conforming [`Mesh`] of counter-clockwise [`CellKind::Triangle`]
    /// cells with 4 boundary edge tags: `0` (`-x`), `1` (`+x`), `2` (`-y`), `3` (`+y`).
    pub fn into_triangle_mesh(&self, region: RegionId) -> Mesh<F> {
        let vertices = self.build_vertices();
        let mut cells = Vec::with_capacity(2 * self.nx * self.ny);

        for j in 0..self.ny {
            for i in 0..self.nx {
                let v00 = self.vertex_index(i, j);
                let v10 = self.vertex_index(i + 1, j);
                let v11 = self.vertex_index(i + 1, j + 1);
                let v01 = self.vertex_index(i, j + 1);
                cells.push(Cell::triangle([v00, v10, v11], region));
                cells.push(Cell::triangle([v00, v11, v01], region));
            }
        }

        let boundary_faces = self.build_boundary_edges();

        Mesh {
            vertices,
            cells,
            boundary_faces,
        }
    }

    fn build_vertices(&self) -> Vec<Point3<F>> {
        let mut vertices = Vec::with_capacity((self.nx + 1) * (self.ny + 1));

        for j in 0..=self.ny {
            for i in 0..=self.nx {
                vertices.push(self.vertex_point(i, j));
            }
        }

        vertices
    }

    fn build_boundary_edges(&self) -> Vec<BoundaryFace> {
        let mut faces = Vec::with_capacity(2 * (self.nx + self.ny));

        // Tag 0: -x boundary (CCW exterior traversal: downward)
        for j in 0..self.ny {
            faces.push(BoundaryFace::edge(
                [self.vertex_index(0, j + 1), self.vertex_index(0, j)],
                BoundaryTag(0),
            ));
        }

        // Tag 1: +x boundary (CCW exterior traversal: upward)
        for j in 0..self.ny {
            faces.push(BoundaryFace::edge(
                [
                    self.vertex_index(self.nx, j),
                    self.vertex_index(self.nx, j + 1),
                ],
                BoundaryTag(1),
            ));
        }

        // Tag 2: -y boundary (CCW exterior traversal: rightward)
        for i in 0..self.nx {
            faces.push(BoundaryFace::edge(
                [self.vertex_index(i, 0), self.vertex_index(i + 1, 0)],
                BoundaryTag(2),
            ));
        }

        // Tag 3: +y boundary (CCW exterior traversal: leftward)
        for i in 0..self.nx {
            faces.push(BoundaryFace::edge(
                [
                    self.vertex_index(i + 1, self.ny),
                    self.vertex_index(i, self.ny),
                ],
                BoundaryTag(3),
            ));
        }

        faces
    }
}

/// Uniform 3D rectilinear grid in static coordinate frame `F`.
///
/// Supports direct hexahedral and conforming Kuhn 6-tetrahedron mesh materialization as well as
/// unit-preserving staggered Yee-grid differential operators (`grad_staggered`, `curl_staggered`,
/// `div_staggered`).
pub struct StructuredGrid3D<F> {
    origin: Point3<F>,
    dx: Length,
    dy: Length,
    dz: Length,
    nx: usize,
    ny: usize,
    nz: usize,
}

impl<F> Copy for StructuredGrid3D<F> {}

impl<F> Clone for StructuredGrid3D<F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F> fmt::Debug for StructuredGrid3D<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StructuredGrid3D")
            .field("origin", &self.origin)
            .field("dx", &self.dx)
            .field("dy", &self.dy)
            .field("dz", &self.dz)
            .field("nx", &self.nx)
            .field("ny", &self.ny)
            .field("nz", &self.nz)
            .finish()
    }
}

impl<F> PartialEq for StructuredGrid3D<F> {
    fn eq(&self, other: &Self) -> bool {
        self.origin == other.origin
            && self.dx == other.dx
            && self.dy == other.dy
            && self.dz == other.dz
            && self.nx == other.nx
            && self.ny == other.ny
            && self.nz == other.nz
    }
}

impl<F> StructuredGrid3D<F> {
    /// Construct a uniform 3D grid with spacings `(dx, dy, dz)` and cell counts `(nx, ny, nz)`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NonFiniteCoordinate`] if `origin` or the far corner is non-finite,
    /// [`MeshError::NonPositiveSpacing`] if any spacing is not finite and strictly positive, or
    /// [`MeshError::InvalidGridDimensions`] if any cell count is zero or causes index overflow.
    pub fn uniform(
        origin: Point3<F>,
        dx: Length,
        dy: Length,
        dz: Length,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> Result<Self, MeshError> {
        if !origin.coordinates().is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        let sx = dx.into_si();
        let sy = dy.into_si();
        let sz = dz.into_si();

        if !sx.is_finite()
            || sx <= 0.0
            || !sy.is_finite()
            || sy <= 0.0
            || !sz.is_finite()
            || sz <= 0.0
        {
            return Err(MeshError::NonPositiveSpacing);
        }

        if nx == 0 || ny == 0 || nz == 0 {
            return Err(MeshError::InvalidGridDimensions);
        }

        let vx = nx.checked_add(1).ok_or(MeshError::InvalidGridDimensions)?;
        let vy = ny.checked_add(1).ok_or(MeshError::InvalidGridDimensions)?;
        let vz = nz.checked_add(1).ok_or(MeshError::InvalidGridDimensions)?;

        let _ = vx
            .checked_mul(vy)
            .and_then(|v| v.checked_mul(vz))
            .ok_or(MeshError::InvalidGridDimensions)?;

        let _ = nx
            .checked_mul(ny)
            .and_then(|c| c.checked_mul(nz))
            .and_then(|c| c.checked_mul(6))
            .ok_or(MeshError::InvalidGridDimensions)?;

        let orig = point_si(origin);

        if !(orig[0] + (nx as f64) * sx).is_finite()
            || !(orig[1] + (ny as f64) * sy).is_finite()
            || !(orig[2] + (nz as f64) * sz).is_finite()
        {
            return Err(MeshError::NonFiniteCoordinate);
        }

        Ok(Self {
            origin,
            dx,
            dy,
            dz,
            nx,
            ny,
            nz,
        })
    }

    /// Minimum corner `(x_min, y_min, z_min)` of the 3D grid.
    #[inline]
    pub fn origin(&self) -> Point3<F> {
        self.origin
    }

    /// Grid spacing along `+x`.
    #[inline]
    pub fn dx(&self) -> Length {
        self.dx
    }

    /// Grid spacing along `+y`.
    #[inline]
    pub fn dy(&self) -> Length {
        self.dy
    }

    /// Grid spacing along `+z`.
    #[inline]
    pub fn dz(&self) -> Length {
        self.dz
    }

    /// Number of cells along `x`.
    #[inline]
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Number of cells along `y`.
    #[inline]
    pub fn ny(&self) -> usize {
        self.ny
    }

    /// Number of cells along `z`.
    #[inline]
    pub fn nz(&self) -> usize {
        self.nz
    }

    /// Linear vertex index for grid node `(i, j, k)` (`0 <= i <= nx`, `0 <= j <= ny`,
    /// `0 <= k <= nz`).
    ///
    /// # Panics
    ///
    /// Panics if any coordinate exceeds the grid node bounds.
    #[inline]
    pub fn vertex_index(&self, i: usize, j: usize, k: usize) -> usize {
        assert!(
            i <= self.nx && j <= self.ny && k <= self.nz,
            "grid vertex ({i}, {j}, {k}) out of bounds ({}, {}, {})",
            self.nx,
            self.ny,
            self.nz
        );

        (k * (self.ny + 1) + j) * (self.nx + 1) + i
    }

    /// Physical coordinate of grid vertex `(i, j, k)` in frame `F`.
    ///
    /// # Panics
    ///
    /// Panics if `i > self.nx()`, `j > self.ny()`, or `k > self.nz()`.
    pub fn vertex_point(&self, i: usize, j: usize, k: usize) -> Point3<F> {
        assert!(
            i <= self.nx && j <= self.ny && k <= self.nz,
            "grid vertex ({i}, {j}, {k}) out of bounds ({}, {}, {})",
            self.nx,
            self.ny,
            self.nz
        );

        let orig = point_si(self.origin);

        point_from_si([
            orig[0] + (i as f64) * self.dx.into_si(),
            orig[1] + (j as f64) * self.dy.into_si(),
            orig[2] + (k as f64) * self.dz.into_si(),
        ])
    }

    /// Physical center coordinate of grid cell `(i, j, k)` in frame `F`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.nx()`, `j >= self.ny()`, or `k >= self.nz()`.
    pub fn cell_center(&self, i: usize, j: usize, k: usize) -> Point3<F> {
        assert!(
            i < self.nx && j < self.ny && k < self.nz,
            "grid cell ({i}, {j}, {k}) out of bounds ({}, {}, {})",
            self.nx,
            self.ny,
            self.nz
        );

        let orig = point_si(self.origin);

        point_from_si([
            orig[0] + (i as f64 + 0.5) * self.dx.into_si(),
            orig[1] + (j as f64 + 0.5) * self.dy.into_si(),
            orig[2] + (k as f64 + 0.5) * self.dz.into_si(),
        ])
    }

    /// Materialize this 3D grid as a [`Mesh`] of [`CellKind::Hexahedron`] cells with 6 outward-
    /// oriented quadrilateral boundary face tags:
    /// `0` (`-x`), `1` (`+x`), `2` (`-y`), `3` (`+y`), `4` (`-z`), `5` (`+z`).
    pub fn into_hex_mesh(&self, region: RegionId) -> Mesh<F> {
        let vertices = self.build_vertices();
        let mut cells = Vec::with_capacity(self.nx * self.ny * self.nz);

        for k in 0..self.nz {
            for j in 0..self.ny {
                for i in 0..self.nx {
                    cells.push(Cell::hexahedron(self.cube_corners(i, j, k), region));
                }
            }
        }

        let boundary_count = 2 * (self.ny * self.nz + self.nx * self.nz + self.nx * self.ny);
        let mut boundary_faces = Vec::with_capacity(boundary_count);

        // Tag 0: -x face (outward normal -x)
        for k in 0..self.nz {
            for j in 0..self.ny {
                let v0 = self.vertex_index(0, j, k);
                let v3 = self.vertex_index(0, j + 1, k);
                let v4 = self.vertex_index(0, j, k + 1);
                let v7 = self.vertex_index(0, j + 1, k + 1);
                boundary_faces.push(BoundaryFace::quad([v0, v4, v7, v3], BoundaryTag(0)));
            }
        }

        // Tag 1: +x face (outward normal +x)
        for k in 0..self.nz {
            for j in 0..self.ny {
                let v1 = self.vertex_index(self.nx, j, k);
                let v2 = self.vertex_index(self.nx, j + 1, k);
                let v5 = self.vertex_index(self.nx, j, k + 1);
                let v6 = self.vertex_index(self.nx, j + 1, k + 1);
                boundary_faces.push(BoundaryFace::quad([v1, v2, v6, v5], BoundaryTag(1)));
            }
        }

        // Tag 2: -y face (outward normal -y)
        for k in 0..self.nz {
            for i in 0..self.nx {
                let v0 = self.vertex_index(i, 0, k);
                let v1 = self.vertex_index(i + 1, 0, k);
                let v4 = self.vertex_index(i, 0, k + 1);
                let v5 = self.vertex_index(i + 1, 0, k + 1);
                boundary_faces.push(BoundaryFace::quad([v0, v1, v5, v4], BoundaryTag(2)));
            }
        }

        // Tag 3: +y face (outward normal +y)
        for k in 0..self.nz {
            for i in 0..self.nx {
                let v3 = self.vertex_index(i, self.ny, k);
                let v2 = self.vertex_index(i + 1, self.ny, k);
                let v7 = self.vertex_index(i, self.ny, k + 1);
                let v6 = self.vertex_index(i + 1, self.ny, k + 1);
                boundary_faces.push(BoundaryFace::quad([v3, v7, v6, v2], BoundaryTag(3)));
            }
        }

        // Tag 4: -z face (outward normal -z)
        for j in 0..self.ny {
            for i in 0..self.nx {
                let v0 = self.vertex_index(i, j, 0);
                let v1 = self.vertex_index(i + 1, j, 0);
                let v2 = self.vertex_index(i + 1, j + 1, 0);
                let v3 = self.vertex_index(i, j + 1, 0);
                boundary_faces.push(BoundaryFace::quad([v0, v3, v2, v1], BoundaryTag(4)));
            }
        }

        // Tag 5: +z face (outward normal +z)
        for j in 0..self.ny {
            for i in 0..self.nx {
                let v4 = self.vertex_index(i, j, self.nz);
                let v5 = self.vertex_index(i + 1, j, self.nz);
                let v6 = self.vertex_index(i + 1, j + 1, self.nz);
                let v7 = self.vertex_index(i, j + 1, self.nz);
                boundary_faces.push(BoundaryFace::quad([v4, v5, v6, v7], BoundaryTag(5)));
            }
        }

        Mesh {
            vertices,
            cells,
            boundary_faces,
        }
    }

    /// Materialize this 3D grid as a conforming [`Mesh`] of positively-oriented
    /// [`CellKind::Tetrahedron`] cells using the Kuhn / Freudenthal 6-tetrahedron decomposition
    /// per cube, together with 6 triangulated outward-oriented boundary face tags:
    /// `0` (`-x`), `1` (`+x`), `2` (`-y`), `3` (`+y`), `4` (`-z`), `5` (`+z`).
    pub fn into_tetrahedral_mesh(&self, region: RegionId) -> Mesh<F> {
        let vertices = self.build_vertices();
        let mut cells = Vec::with_capacity(6 * self.nx * self.ny * self.nz);

        for k in 0..self.nz {
            for j in 0..self.ny {
                for i in 0..self.nx {
                    let corners = self.cube_corners(i, j, k);

                    for tet in hex_kuhn_tets(corners) {
                        cells.push(Cell::tetrahedron(tet, region));
                    }
                }
            }
        }

        let boundary_count = 4 * (self.ny * self.nz + self.nx * self.nz + self.nx * self.ny);
        let mut boundary_faces = Vec::with_capacity(boundary_count);

        // Tag 0: -x face (split along v0-v7, outward normal -x)
        for k in 0..self.nz {
            for j in 0..self.ny {
                let v0 = self.vertex_index(0, j, k);
                let v3 = self.vertex_index(0, j + 1, k);
                let v4 = self.vertex_index(0, j, k + 1);
                let v7 = self.vertex_index(0, j + 1, k + 1);
                boundary_faces.push(BoundaryFace::triangle([v0, v7, v3], BoundaryTag(0)));
                boundary_faces.push(BoundaryFace::triangle([v0, v4, v7], BoundaryTag(0)));
            }
        }

        // Tag 1: +x face (split along v1-v6, outward normal +x)
        for k in 0..self.nz {
            for j in 0..self.ny {
                let v1 = self.vertex_index(self.nx, j, k);
                let v2 = self.vertex_index(self.nx, j + 1, k);
                let v5 = self.vertex_index(self.nx, j, k + 1);
                let v6 = self.vertex_index(self.nx, j + 1, k + 1);
                boundary_faces.push(BoundaryFace::triangle([v1, v2, v6], BoundaryTag(1)));
                boundary_faces.push(BoundaryFace::triangle([v1, v6, v5], BoundaryTag(1)));
            }
        }

        // Tag 2: -y face (split along v0-v5, outward normal -y)
        for k in 0..self.nz {
            for i in 0..self.nx {
                let v0 = self.vertex_index(i, 0, k);
                let v1 = self.vertex_index(i + 1, 0, k);
                let v4 = self.vertex_index(i, 0, k + 1);
                let v5 = self.vertex_index(i + 1, 0, k + 1);
                boundary_faces.push(BoundaryFace::triangle([v0, v1, v5], BoundaryTag(2)));
                boundary_faces.push(BoundaryFace::triangle([v0, v5, v4], BoundaryTag(2)));
            }
        }

        // Tag 3: +y face (split along v3-v6, outward normal +y)
        for k in 0..self.nz {
            for i in 0..self.nx {
                let v3 = self.vertex_index(i, self.ny, k);
                let v2 = self.vertex_index(i + 1, self.ny, k);
                let v7 = self.vertex_index(i, self.ny, k + 1);
                let v6 = self.vertex_index(i + 1, self.ny, k + 1);
                boundary_faces.push(BoundaryFace::triangle([v3, v6, v2], BoundaryTag(3)));
                boundary_faces.push(BoundaryFace::triangle([v3, v7, v6], BoundaryTag(3)));
            }
        }

        // Tag 4: -z face (split along v0-v2, outward normal -z)
        for j in 0..self.ny {
            for i in 0..self.nx {
                let v0 = self.vertex_index(i, j, 0);
                let v1 = self.vertex_index(i + 1, j, 0);
                let v2 = self.vertex_index(i + 1, j + 1, 0);
                let v3 = self.vertex_index(i, j + 1, 0);
                boundary_faces.push(BoundaryFace::triangle([v0, v2, v1], BoundaryTag(4)));
                boundary_faces.push(BoundaryFace::triangle([v0, v3, v2], BoundaryTag(4)));
            }
        }

        // Tag 5: +z face (split along v4-v6, outward normal +z)
        for j in 0..self.ny {
            for i in 0..self.nx {
                let v4 = self.vertex_index(i, j, self.nz);
                let v5 = self.vertex_index(i + 1, j, self.nz);
                let v6 = self.vertex_index(i + 1, j + 1, self.nz);
                let v7 = self.vertex_index(i, j + 1, self.nz);
                boundary_faces.push(BoundaryFace::triangle([v4, v5, v6], BoundaryTag(5)));
                boundary_faces.push(BoundaryFace::triangle([v4, v6, v7], BoundaryTag(5)));
            }
        }

        Mesh {
            vertices,
            cells,
            boundary_faces,
        }
    }

    fn build_vertices(&self) -> Vec<Point3<F>> {
        let mut vertices = Vec::with_capacity((self.nx + 1) * (self.ny + 1) * (self.nz + 1));

        for k in 0..=self.nz {
            for j in 0..=self.ny {
                for i in 0..=self.nx {
                    vertices.push(self.vertex_point(i, j, k));
                }
            }
        }

        vertices
    }

    #[inline]
    fn cube_corners(&self, i: usize, j: usize, k: usize) -> [usize; 8] {
        [
            self.vertex_index(i, j, k),
            self.vertex_index(i + 1, j, k),
            self.vertex_index(i + 1, j + 1, k),
            self.vertex_index(i, j + 1, k),
            self.vertex_index(i, j, k + 1),
            self.vertex_index(i + 1, j, k + 1),
            self.vertex_index(i + 1, j + 1, k + 1),
            self.vertex_index(i, j + 1, k + 1),
        ]
    }
}

#[cfg(feature = "serde")]
mod serde_mesh {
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
}
