//! Core mesh topology, region/boundary tag, and error types.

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

/// A single finite-element cell referencing vertices in a [`Mesh`](super::Mesh), tagged with a
/// [`RegionId`].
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
