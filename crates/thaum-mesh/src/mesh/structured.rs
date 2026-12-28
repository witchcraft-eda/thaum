//! Uniform 1D, 2D, and 3D structured rectilinear grids and conforming mesh materialization.

use alloc::vec::Vec;
use core::fmt;

use thaum::f64::{Length, Number};
use thaum::{Coordinate, Vector};
use thaum_geometry::Point3;

use super::geometry::{hex_kuhn_tets, norm3, point_from_si, point_si};
use super::types::{BoundaryFace, BoundaryTag, Cell, MeshError, RegionId};
use super::unstructured::Mesh;

/// Uniform 1D structured grid along a direction in frame `F`.
pub struct StructuredGrid1D<F> {
    pub(super) origin: Point3<F>,
    pub(super) unit_direction: [f64; 3],
    pub(super) spacing: Length,
    pub(super) cells: usize,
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

    /// Materialize this 1D grid as a [`Mesh`] of [`CellKind::Segment`](super::CellKind::Segment)
    /// cells with endpoint boundary tags `BoundaryTag(0)` (start) and `BoundaryTag(1)` (end).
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
    pub(super) origin: Point3<F>,
    pub(super) dx: Length,
    pub(super) dy: Length,
    pub(super) nx: usize,
    pub(super) ny: usize,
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

    /// Materialize this grid as a [`Mesh`] of [`CellKind::Quad`](super::CellKind::Quad) cells with
    /// 4 boundary edge tags: `0` (`-x`), `1` (`+x`), `2` (`-y`), `3` (`+y`).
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

    /// Materialize this grid as a conforming [`Mesh`] of counter-clockwise
    /// [`CellKind::Triangle`](super::CellKind::Triangle) cells with 4 boundary edge tags:
    /// `0` (`-x`), `1` (`+x`), `2` (`-y`), `3` (`+y`).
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
    pub(super) origin: Point3<F>,
    pub(super) dx: Length,
    pub(super) dy: Length,
    pub(super) dz: Length,
    pub(super) nx: usize,
    pub(super) ny: usize,
    pub(super) nz: usize,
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

    /// Materialize this 3D grid as a [`Mesh`] of
    /// [`CellKind::Hexahedron`](super::CellKind::Hexahedron) cells with 6 outward-oriented
    /// quadrilateral boundary face tags:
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
    /// [`CellKind::Tetrahedron`](super::CellKind::Tetrahedron) cells using the Kuhn / Freudenthal
    /// 6-tetrahedron decomposition per cube, together with 6 triangulated outward-oriented
    /// boundary face tags:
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
