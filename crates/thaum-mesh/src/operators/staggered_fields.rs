//! Staggered 3D Yee-grid field containers (nodal, edge, face, and cell cochains).

use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;

use thaum::{Coordinate, Vector};
use thaum_geometry::Point3;

use crate::mesh::{MeshError, StructuredGrid3D, point_from_si, point_si};

use super::idx3;

/// Scalar 0-cochain field defined on the `(nx + 1, ny + 1, nz + 1)` nodes of a
/// [`StructuredGrid3D`] in frame `F`.
pub struct NodalScalarField<Q, F> {
    pub(super) nx_nodes: usize,
    pub(super) ny_nodes: usize,
    pub(super) nz_nodes: usize,
    pub(super) values: Vec<Q>,
    pub(super) frame: PhantomData<fn() -> F>,
}

impl<Q: Clone, F> Clone for NodalScalarField<Q, F> {
    fn clone(&self) -> Self {
        Self {
            nx_nodes: self.nx_nodes,
            ny_nodes: self.ny_nodes,
            nz_nodes: self.nz_nodes,
            values: self.values.clone(),
            frame: PhantomData,
        }
    }
}

impl<Q: fmt::Debug, F> fmt::Debug for NodalScalarField<Q, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NodalScalarField")
            .field("dims", &(self.nx_nodes, self.ny_nodes, self.nz_nodes))
            .field("values", &self.values)
            .finish()
    }
}

impl<Q: PartialEq, F> PartialEq for NodalScalarField<Q, F> {
    fn eq(&self, other: &Self) -> bool {
        self.nx_nodes == other.nx_nodes
            && self.ny_nodes == other.ny_nodes
            && self.nz_nodes == other.nz_nodes
            && self.values == other.values
    }
}

impl<Q, F> NodalScalarField<Q, F> {
    /// Construct a nodal scalar field with node counts `(nx_nodes, ny_nodes, nz_nodes)`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if any dimension is zero or overflows, or
    /// [`MeshError::FieldLengthMismatch`] if `values.len() != nx_nodes * ny_nodes * nz_nodes`.
    pub fn new(
        nx_nodes: usize,
        ny_nodes: usize,
        nz_nodes: usize,
        values: Vec<Q>,
    ) -> Result<Self, MeshError> {
        if nx_nodes == 0 || ny_nodes == 0 || nz_nodes == 0 {
            return Err(MeshError::InvalidGridDimensions);
        }

        let expected = nx_nodes
            .checked_mul(ny_nodes)
            .and_then(|n| n.checked_mul(nz_nodes))
            .ok_or(MeshError::InvalidGridDimensions)?;

        if values.len() != expected {
            return Err(MeshError::FieldLengthMismatch {
                expected,
                actual: values.len(),
            });
        }

        Ok(Self {
            nx_nodes,
            ny_nodes,
            nz_nodes,
            values,
            frame: PhantomData,
        })
    }

    /// Sample a scalar function at every node `(i, j, k)` of `grid`.
    pub fn from_grid_fn(grid: &StructuredGrid3D<F>, mut f: impl FnMut(Point3<F>) -> Q) -> Self {
        let nx_nodes = grid.nx() + 1;
        let ny_nodes = grid.ny() + 1;
        let nz_nodes = grid.nz() + 1;
        let mut values = Vec::with_capacity(nx_nodes * ny_nodes * nz_nodes);

        for k in 0..nz_nodes {
            for j in 0..ny_nodes {
                for i in 0..nx_nodes {
                    values.push(f(grid.vertex_point(i, j, k)));
                }
            }
        }

        Self {
            nx_nodes,
            ny_nodes,
            nz_nodes,
            values,
            frame: PhantomData,
        }
    }

    /// Allocate a zero-initialized nodal scalar field sized for `grid`.
    pub fn zeros_for_grid(grid: &StructuredGrid3D<F>) -> Self
    where
        Q: Coordinate<Scalar = f64>,
    {
        let nx_nodes = grid.nx() + 1;
        let ny_nodes = grid.ny() + 1;
        let nz_nodes = grid.nz() + 1;

        Self {
            nx_nodes,
            ny_nodes,
            nz_nodes,
            values: alloc::vec![Q::from_si(0.0); nx_nodes * ny_nodes * nz_nodes],
            frame: PhantomData,
        }
    }

    /// Node counts `(nx_nodes, ny_nodes, nz_nodes)`.
    #[inline]
    pub const fn dims(&self) -> (usize, usize, usize) {
        (self.nx_nodes, self.ny_nodes, self.nz_nodes)
    }

    /// Borrow all nodal values in `k`-major, `j`-middle, `i`-minor order.
    #[inline]
    pub fn values(&self) -> &[Q] {
        &self.values
    }

    /// Mutably borrow all nodal values in `k`-major, `j`-middle, `i`-minor order.
    #[inline]
    pub fn values_mut(&mut self) -> &mut [Q] {
        &mut self.values
    }

    /// Borrow the nodal value at `(i, j, k)`.
    #[inline]
    pub fn get(&self, i: usize, j: usize, k: usize) -> Option<&Q> {
        if i < self.nx_nodes && j < self.ny_nodes && k < self.nz_nodes {
            Some(&self.values[idx3(i, j, k, self.nx_nodes, self.ny_nodes)])
        } else {
            None
        }
    }

    /// Mutably borrow the nodal value at `(i, j, k)`.
    #[inline]
    pub fn get_mut(&mut self, i: usize, j: usize, k: usize) -> Option<&mut Q> {
        if i < self.nx_nodes && j < self.ny_nodes && k < self.nz_nodes {
            let index = idx3(i, j, k, self.nx_nodes, self.ny_nodes);
            Some(&mut self.values[index])
        } else {
            None
        }
    }
}

/// Scalar 3-cochain density field defined on the `(nx, ny, nz)` cells of a [`StructuredGrid3D`]
/// in frame `F`.
pub struct CellScalarField<Q, F> {
    pub(super) nx: usize,
    pub(super) ny: usize,
    pub(super) nz: usize,
    pub(super) values: Vec<Q>,
    pub(super) frame: PhantomData<fn() -> F>,
}

impl<Q: Clone, F> Clone for CellScalarField<Q, F> {
    fn clone(&self) -> Self {
        Self {
            nx: self.nx,
            ny: self.ny,
            nz: self.nz,
            values: self.values.clone(),
            frame: PhantomData,
        }
    }
}

impl<Q: fmt::Debug, F> fmt::Debug for CellScalarField<Q, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CellScalarField")
            .field("dims", &(self.nx, self.ny, self.nz))
            .field("values", &self.values)
            .finish()
    }
}

impl<Q: PartialEq, F> PartialEq for CellScalarField<Q, F> {
    fn eq(&self, other: &Self) -> bool {
        self.nx == other.nx
            && self.ny == other.ny
            && self.nz == other.nz
            && self.values == other.values
    }
}

impl<Q, F> CellScalarField<Q, F> {
    /// Construct a cell-centered scalar field with cell counts `(nx, ny, nz)`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if any dimension is zero or overflows, or
    /// [`MeshError::FieldLengthMismatch`] if `values.len() != nx * ny * nz`.
    pub fn new(nx: usize, ny: usize, nz: usize, values: Vec<Q>) -> Result<Self, MeshError> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(MeshError::InvalidGridDimensions);
        }

        let expected = nx
            .checked_mul(ny)
            .and_then(|n| n.checked_mul(nz))
            .ok_or(MeshError::InvalidGridDimensions)?;

        if values.len() != expected {
            return Err(MeshError::FieldLengthMismatch {
                expected,
                actual: values.len(),
            });
        }

        Ok(Self {
            nx,
            ny,
            nz,
            values,
            frame: PhantomData,
        })
    }

    /// Sample a scalar function at every cell center `(i, j, k)` of `grid`.
    pub fn from_grid_fn(grid: &StructuredGrid3D<F>, mut f: impl FnMut(Point3<F>) -> Q) -> Self {
        let nx = grid.nx();
        let ny = grid.ny();
        let nz = grid.nz();
        let mut values = Vec::with_capacity(nx * ny * nz);

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    values.push(f(grid.cell_center(i, j, k)));
                }
            }
        }

        Self {
            nx,
            ny,
            nz,
            values,
            frame: PhantomData,
        }
    }

    /// Allocate a zero-initialized cell scalar field sized for `grid` (reusable with
    /// [`StructuredGrid3D::div_staggered_into`]).
    pub fn zeros_for_grid(grid: &StructuredGrid3D<F>) -> Self
    where
        Q: Coordinate<Scalar = f64>,
    {
        let nx = grid.nx();
        let ny = grid.ny();
        let nz = grid.nz();

        Self {
            nx,
            ny,
            nz,
            values: alloc::vec![Q::from_si(0.0); nx * ny * nz],
            frame: PhantomData,
        }
    }

    /// Cell counts `(nx, ny, nz)`.
    #[inline]
    pub const fn dims(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.nz)
    }

    /// Borrow all cell values in `k`-major, `j`-middle, `i`-minor order.
    #[inline]
    pub fn values(&self) -> &[Q] {
        &self.values
    }

    /// Mutably borrow all cell values in `k`-major, `j`-middle, `i`-minor order.
    #[inline]
    pub fn values_mut(&mut self) -> &mut [Q] {
        &mut self.values
    }

    /// Borrow the cell value at `(i, j, k)`.
    #[inline]
    pub fn get(&self, i: usize, j: usize, k: usize) -> Option<&Q> {
        if i < self.nx && j < self.ny && k < self.nz {
            Some(&self.values[idx3(i, j, k, self.nx, self.ny)])
        } else {
            None
        }
    }

    /// Mutably borrow the cell value at `(i, j, k)`.
    #[inline]
    pub fn get_mut(&mut self, i: usize, j: usize, k: usize) -> Option<&mut Q> {
        if i < self.nx && j < self.ny && k < self.nz {
            let index = idx3(i, j, k, self.nx, self.ny);
            Some(&mut self.values[index])
        } else {
            None
        }
    }
}

/// Edge-staggered vector field on a 3D Yee grid of `(nx, ny, nz)` cells in frame `F`.
///
/// Component storage shapes:
/// - `x`-edges: `(nx, ny + 1, nz + 1)`
/// - `y`-edges: `(nx + 1, ny, nz + 1)`
/// - `z`-edges: `(nx + 1, ny + 1, nz)`
pub struct StaggeredEdgeField<Q, F> {
    pub(super) nx: usize,
    pub(super) ny: usize,
    pub(super) nz: usize,
    pub(super) x: Vec<Q>,
    pub(super) y: Vec<Q>,
    pub(super) z: Vec<Q>,
    pub(super) frame: PhantomData<fn() -> F>,
}

impl<Q: Clone, F> Clone for StaggeredEdgeField<Q, F> {
    fn clone(&self) -> Self {
        Self {
            nx: self.nx,
            ny: self.ny,
            nz: self.nz,
            x: self.x.clone(),
            y: self.y.clone(),
            z: self.z.clone(),
            frame: PhantomData,
        }
    }
}

impl<Q: fmt::Debug, F> fmt::Debug for StaggeredEdgeField<Q, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StaggeredEdgeField")
            .field("grid_dims", &(self.nx, self.ny, self.nz))
            .field("x", &self.x)
            .field("y", &self.y)
            .field("z", &self.z)
            .finish()
    }
}

impl<Q: PartialEq, F> PartialEq for StaggeredEdgeField<Q, F> {
    fn eq(&self, other: &Self) -> bool {
        self.nx == other.nx
            && self.ny == other.ny
            && self.nz == other.nz
            && self.x == other.x
            && self.y == other.y
            && self.z == other.z
    }
}

impl<Q, F> StaggeredEdgeField<Q, F> {
    /// Construct an edge-staggered field for a `(nx, ny, nz)` grid from its `x`, `y`, and `z`
    /// edge arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if any grid dimension is zero or overflows, or
    /// [`MeshError::FieldLengthMismatch`] if any component array has the wrong length.
    pub fn new(
        nx: usize,
        ny: usize,
        nz: usize,
        x: Vec<Q>,
        y: Vec<Q>,
        z: Vec<Q>,
    ) -> Result<Self, MeshError> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(MeshError::InvalidGridDimensions);
        }

        let nx1 = nx.checked_add(1).ok_or(MeshError::InvalidGridDimensions)?;
        let ny1 = ny.checked_add(1).ok_or(MeshError::InvalidGridDimensions)?;
        let nz1 = nz.checked_add(1).ok_or(MeshError::InvalidGridDimensions)?;

        let ex = nx
            .checked_mul(ny1)
            .and_then(|n| n.checked_mul(nz1))
            .ok_or(MeshError::InvalidGridDimensions)?;
        let ey = nx1
            .checked_mul(ny)
            .and_then(|n| n.checked_mul(nz1))
            .ok_or(MeshError::InvalidGridDimensions)?;
        let ez = nx1
            .checked_mul(ny1)
            .and_then(|n| n.checked_mul(nz))
            .ok_or(MeshError::InvalidGridDimensions)?;

        if x.len() != ex {
            return Err(MeshError::FieldLengthMismatch {
                expected: ex,
                actual: x.len(),
            });
        }

        if y.len() != ey {
            return Err(MeshError::FieldLengthMismatch {
                expected: ey,
                actual: y.len(),
            });
        }

        if z.len() != ez {
            return Err(MeshError::FieldLengthMismatch {
                expected: ez,
                actual: z.len(),
            });
        }

        Ok(Self {
            nx,
            ny,
            nz,
            x,
            y,
            z,
            frame: PhantomData,
        })
    }

    /// Sample a vector field at the midpoint of every `x`, `y`, and `z` grid edge.
    pub fn from_grid_fn(
        grid: &StructuredGrid3D<F>,
        mut f: impl FnMut(Point3<F>) -> Vector<Q, 3, F>,
    ) -> Self
    where
        Q: Copy,
    {
        let nx = grid.nx();
        let ny = grid.ny();
        let nz = grid.nz();
        let orig = point_si(grid.origin());
        let dx = grid.dx().into_si();
        let dy = grid.dy().into_si();
        let dz = grid.dz().into_si();

        let mut x = Vec::with_capacity(nx * (ny + 1) * (nz + 1));

        for k in 0..=nz {
            for j in 0..=ny {
                for i in 0..nx {
                    let p = point_from_si([
                        orig[0] + (i as f64 + 0.5) * dx,
                        orig[1] + (j as f64) * dy,
                        orig[2] + (k as f64) * dz,
                    ]);
                    x.push(f(p)[0]);
                }
            }
        }

        let mut y = Vec::with_capacity((nx + 1) * ny * (nz + 1));

        for k in 0..=nz {
            for j in 0..ny {
                for i in 0..=nx {
                    let p = point_from_si([
                        orig[0] + (i as f64) * dx,
                        orig[1] + (j as f64 + 0.5) * dy,
                        orig[2] + (k as f64) * dz,
                    ]);
                    y.push(f(p)[1]);
                }
            }
        }

        let mut z = Vec::with_capacity((nx + 1) * (ny + 1) * nz);

        for k in 0..nz {
            for j in 0..=ny {
                for i in 0..=nx {
                    let p = point_from_si([
                        orig[0] + (i as f64) * dx,
                        orig[1] + (j as f64) * dy,
                        orig[2] + (k as f64 + 0.5) * dz,
                    ]);
                    z.push(f(p)[2]);
                }
            }
        }

        Self {
            nx,
            ny,
            nz,
            x,
            y,
            z,
            frame: PhantomData,
        }
    }

    /// Underlying grid cell counts `(nx, ny, nz)`.
    #[inline]
    pub const fn grid_dims(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.nz)
    }

    /// Borrow `x`-edge values of shape `(nx, ny + 1, nz + 1)`.
    #[inline]
    pub fn x(&self) -> &[Q] {
        &self.x
    }

    /// Borrow `y`-edge values of shape `(nx + 1, ny, nz + 1)`.
    #[inline]
    pub fn y(&self) -> &[Q] {
        &self.y
    }

    /// Borrow `z`-edge values of shape `(nx + 1, ny + 1, nz)`.
    #[inline]
    pub fn z(&self) -> &[Q] {
        &self.z
    }

    /// Mutably borrow `x`-edge values.
    #[inline]
    pub fn x_mut(&mut self) -> &mut [Q] {
        &mut self.x
    }

    /// Mutably borrow `y`-edge values.
    #[inline]
    pub fn y_mut(&mut self) -> &mut [Q] {
        &mut self.y
    }

    /// Mutably borrow `z`-edge values.
    #[inline]
    pub fn z_mut(&mut self) -> &mut [Q] {
        &mut self.z
    }

    /// Borrow `x`-edge value at `(i, j, k)`.
    #[inline]
    pub fn get_x(&self, i: usize, j: usize, k: usize) -> Option<&Q> {
        if i < self.nx && j <= self.ny && k <= self.nz {
            Some(&self.x[idx3(i, j, k, self.nx, self.ny + 1)])
        } else {
            None
        }
    }

    /// Borrow `y`-edge value at `(i, j, k)`.
    #[inline]
    pub fn get_y(&self, i: usize, j: usize, k: usize) -> Option<&Q> {
        if i <= self.nx && j < self.ny && k <= self.nz {
            Some(&self.y[idx3(i, j, k, self.nx + 1, self.ny)])
        } else {
            None
        }
    }

    /// Borrow `z`-edge value at `(i, j, k)`.
    #[inline]
    pub fn get_z(&self, i: usize, j: usize, k: usize) -> Option<&Q> {
        if i <= self.nx && j <= self.ny && k < self.nz {
            Some(&self.z[idx3(i, j, k, self.nx + 1, self.ny + 1)])
        } else {
            None
        }
    }

    /// Allocate a zero-initialized edge-staggered field sized for `grid` (reusable with
    /// [`StructuredGrid3D::grad_staggered_into`]).
    pub fn zeros_for_grid(grid: &StructuredGrid3D<F>) -> Self
    where
        Q: Coordinate<Scalar = f64>,
    {
        let nx = grid.nx();
        let ny = grid.ny();
        let nz = grid.nz();
        let zero = Q::from_si(0.0);

        Self {
            nx,
            ny,
            nz,
            x: alloc::vec![zero; nx * (ny + 1) * (nz + 1)],
            y: alloc::vec![zero; (nx + 1) * ny * (nz + 1)],
            z: alloc::vec![zero; (nx + 1) * (ny + 1) * nz],
            frame: PhantomData,
        }
    }
}

/// Face-staggered normal flux field on a 3D Yee grid of `(nx, ny, nz)` cells in frame `F`.
///
/// Component storage shapes:
/// - `x`-faces: `(nx + 1, ny, nz)`
/// - `y`-faces: `(nx, ny + 1, nz)`
/// - `z`-faces: `(nx, ny, nz + 1)`
pub struct StaggeredFaceField<Q, F> {
    pub(super) nx: usize,
    pub(super) ny: usize,
    pub(super) nz: usize,
    pub(super) x: Vec<Q>,
    pub(super) y: Vec<Q>,
    pub(super) z: Vec<Q>,
    pub(super) frame: PhantomData<fn() -> F>,
}

impl<Q: Clone, F> Clone for StaggeredFaceField<Q, F> {
    fn clone(&self) -> Self {
        Self {
            nx: self.nx,
            ny: self.ny,
            nz: self.nz,
            x: self.x.clone(),
            y: self.y.clone(),
            z: self.z.clone(),
            frame: PhantomData,
        }
    }
}

impl<Q: fmt::Debug, F> fmt::Debug for StaggeredFaceField<Q, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StaggeredFaceField")
            .field("grid_dims", &(self.nx, self.ny, self.nz))
            .field("x", &self.x)
            .field("y", &self.y)
            .field("z", &self.z)
            .finish()
    }
}

impl<Q: PartialEq, F> PartialEq for StaggeredFaceField<Q, F> {
    fn eq(&self, other: &Self) -> bool {
        self.nx == other.nx
            && self.ny == other.ny
            && self.nz == other.nz
            && self.x == other.x
            && self.y == other.y
            && self.z == other.z
    }
}

impl<Q, F> StaggeredFaceField<Q, F> {
    /// Construct a face-staggered field for a `(nx, ny, nz)` grid from its `x`, `y`, and `z`
    /// face arrays.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if any grid dimension is zero or overflows, or
    /// [`MeshError::FieldLengthMismatch`] if any component array has the wrong length.
    pub fn new(
        nx: usize,
        ny: usize,
        nz: usize,
        x: Vec<Q>,
        y: Vec<Q>,
        z: Vec<Q>,
    ) -> Result<Self, MeshError> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(MeshError::InvalidGridDimensions);
        }

        let nx1 = nx.checked_add(1).ok_or(MeshError::InvalidGridDimensions)?;
        let ny1 = ny.checked_add(1).ok_or(MeshError::InvalidGridDimensions)?;
        let nz1 = nz.checked_add(1).ok_or(MeshError::InvalidGridDimensions)?;

        let fx = nx1
            .checked_mul(ny)
            .and_then(|n| n.checked_mul(nz))
            .ok_or(MeshError::InvalidGridDimensions)?;
        let fy = nx
            .checked_mul(ny1)
            .and_then(|n| n.checked_mul(nz))
            .ok_or(MeshError::InvalidGridDimensions)?;
        let fz = nx
            .checked_mul(ny)
            .and_then(|n| n.checked_mul(nz1))
            .ok_or(MeshError::InvalidGridDimensions)?;

        if x.len() != fx {
            return Err(MeshError::FieldLengthMismatch {
                expected: fx,
                actual: x.len(),
            });
        }

        if y.len() != fy {
            return Err(MeshError::FieldLengthMismatch {
                expected: fy,
                actual: y.len(),
            });
        }

        if z.len() != fz {
            return Err(MeshError::FieldLengthMismatch {
                expected: fz,
                actual: z.len(),
            });
        }

        Ok(Self {
            nx,
            ny,
            nz,
            x,
            y,
            z,
            frame: PhantomData,
        })
    }

    /// Sample a vector field at the center of every `x`, `y`, and `z` grid face.
    pub fn from_grid_fn(
        grid: &StructuredGrid3D<F>,
        mut f: impl FnMut(Point3<F>) -> Vector<Q, 3, F>,
    ) -> Self
    where
        Q: Copy,
    {
        let nx = grid.nx();
        let ny = grid.ny();
        let nz = grid.nz();
        let orig = point_si(grid.origin());
        let dx = grid.dx().into_si();
        let dy = grid.dy().into_si();
        let dz = grid.dz().into_si();

        let mut x = Vec::with_capacity((nx + 1) * ny * nz);

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..=nx {
                    let p = point_from_si([
                        orig[0] + (i as f64) * dx,
                        orig[1] + (j as f64 + 0.5) * dy,
                        orig[2] + (k as f64 + 0.5) * dz,
                    ]);
                    x.push(f(p)[0]);
                }
            }
        }

        let mut y = Vec::with_capacity(nx * (ny + 1) * nz);

        for k in 0..nz {
            for j in 0..=ny {
                for i in 0..nx {
                    let p = point_from_si([
                        orig[0] + (i as f64 + 0.5) * dx,
                        orig[1] + (j as f64) * dy,
                        orig[2] + (k as f64 + 0.5) * dz,
                    ]);
                    y.push(f(p)[1]);
                }
            }
        }

        let mut z = Vec::with_capacity(nx * ny * (nz + 1));

        for k in 0..=nz {
            for j in 0..ny {
                for i in 0..nx {
                    let p = point_from_si([
                        orig[0] + (i as f64 + 0.5) * dx,
                        orig[1] + (j as f64 + 0.5) * dy,
                        orig[2] + (k as f64) * dz,
                    ]);
                    z.push(f(p)[2]);
                }
            }
        }

        Self {
            nx,
            ny,
            nz,
            x,
            y,
            z,
            frame: PhantomData,
        }
    }

    /// Underlying grid cell counts `(nx, ny, nz)`.
    #[inline]
    pub const fn grid_dims(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.nz)
    }

    /// Borrow `x`-face values of shape `(nx + 1, ny, nz)`.
    #[inline]
    pub fn x(&self) -> &[Q] {
        &self.x
    }

    /// Borrow `y`-face values of shape `(nx, ny + 1, nz)`.
    #[inline]
    pub fn y(&self) -> &[Q] {
        &self.y
    }

    /// Borrow `z`-face values of shape `(nx, ny, nz + 1)`.
    #[inline]
    pub fn z(&self) -> &[Q] {
        &self.z
    }

    /// Mutably borrow `x`-face values.
    #[inline]
    pub fn x_mut(&mut self) -> &mut [Q] {
        &mut self.x
    }

    /// Mutably borrow `y`-face values.
    #[inline]
    pub fn y_mut(&mut self) -> &mut [Q] {
        &mut self.y
    }

    /// Mutably borrow `z`-face values.
    #[inline]
    pub fn z_mut(&mut self) -> &mut [Q] {
        &mut self.z
    }

    /// Borrow `x`-face value at `(i, j, k)`.
    #[inline]
    pub fn get_x(&self, i: usize, j: usize, k: usize) -> Option<&Q> {
        if i <= self.nx && j < self.ny && k < self.nz {
            Some(&self.x[idx3(i, j, k, self.nx + 1, self.ny)])
        } else {
            None
        }
    }

    /// Borrow `y`-face value at `(i, j, k)`.
    #[inline]
    pub fn get_y(&self, i: usize, j: usize, k: usize) -> Option<&Q> {
        if i < self.nx && j <= self.ny && k < self.nz {
            Some(&self.y[idx3(i, j, k, self.nx, self.ny + 1)])
        } else {
            None
        }
    }

    /// Borrow `z`-face value at `(i, j, k)`.
    #[inline]
    pub fn get_z(&self, i: usize, j: usize, k: usize) -> Option<&Q> {
        if i < self.nx && j < self.ny && k <= self.nz {
            Some(&self.z[idx3(i, j, k, self.nx, self.ny)])
        } else {
            None
        }
    }

    /// Allocate a zero-initialized face-staggered field sized for `grid` (reusable with
    /// [`StructuredGrid3D::curl_staggered_into`]).
    pub fn zeros_for_grid(grid: &StructuredGrid3D<F>) -> Self
    where
        Q: Coordinate<Scalar = f64>,
    {
        let nx = grid.nx();
        let ny = grid.ny();
        let nz = grid.nz();
        let zero = Q::from_si(0.0);

        Self {
            nx,
            ny,
            nz,
            x: alloc::vec![zero; (nx + 1) * ny * nz],
            y: alloc::vec![zero; nx * (ny + 1) * nz],
            z: alloc::vec![zero; nx * ny * (nz + 1)],
            frame: PhantomData,
        }
    }
}
