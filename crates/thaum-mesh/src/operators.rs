//! Unit- and frame-preserving discrete differential operators on tetrahedral, triangular,
//! simplicial DEC, and 3D staggered Yee-grid discretizations.

use alloc::collections::BTreeMap;
use alloc::collections::btree_map::Entry;
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;
use core::ops::{Div, Mul};

use thaum::f64::{Area, Length, Volume};
use thaum::{Coordinate, Magnitude, Vector};
use thaum_geometry::Point3;

use crate::mesh::{
    CellVertices, DEGENERACY_REL_TOL, Mesh, MeshError, StructuredGrid3D, cross3, dot3, norm3,
    point_from_si, point_si, sub3, tet_signed_volume_si, triangle_area_si,
};

#[inline]
const fn idx3(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    (k * ny + j) * nx + i
}

fn check_scalar_slice<Q: Coordinate<Scalar = f64>>(
    values: &[Q],
    expected: usize,
) -> Result<(), MeshError> {
    if values.len() != expected {
        return Err(MeshError::FieldLengthMismatch {
            expected,
            actual: values.len(),
        });
    }

    if values.iter().any(|v| !v.into_si().is_finite()) {
        return Err(MeshError::NonFiniteCoordinate);
    }

    Ok(())
}

fn check_vector_slice<Q: Coordinate<Scalar = f64>, F>(
    values: &[Vector<Q, 3, F>],
    expected: usize,
) -> Result<(), MeshError> {
    if values.len() != expected {
        return Err(MeshError::FieldLengthMismatch {
            expected,
            actual: values.len(),
        });
    }

    if values
        .iter()
        .any(|v| v.as_array().iter().any(|c| !c.into_si().is_finite()))
    {
        return Err(MeshError::NonFiniteCoordinate);
    }

    Ok(())
}

/// Exact barycentric gradients `[∇λ₁, ∇λ₂, ∇λ₃]` in `1/m` for tetrahedron `[p0, p1, p2, p3]`.
///
/// The remaining gradient satisfies `∇λ₀ = -(∇λ₁ + ∇λ₂ + ∇λ₃)`. Orientation sign cancels
/// automatically between numerator cross products and signed `6 * V_K`.
fn tet_barycentric_gradients(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    p3: [f64; 3],
    cell_index: usize,
) -> Result<[[f64; 3]; 3], MeshError> {
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let e3 = sub3(p3, p0);

    let c23 = cross3(e2, e3);
    let c31 = cross3(e3, e1);
    let c12 = cross3(e1, e2);

    let det6 = dot3(e1, c23);
    let scale = norm3(e1) * norm3(e2) * norm3(e3);

    if !det6.is_finite() || scale <= 0.0 || Magnitude::abs(det6) <= DEGENERACY_REL_TOL * scale {
        return Err(MeshError::DegenerateCell { cell_index });
    }

    let inv_det = 1.0 / det6;

    Ok([
        c23.map(|v| v * inv_det),
        c31.map(|v| v * inv_det),
        c12.map(|v| v * inv_det),
    ])
}

/// Exact in-plane barycentric gradients `[∇λ₁, ∇λ₂]` in `1/m` for triangle `[p0, p1, p2]`.
fn tri_barycentric_gradients(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    cell_index: usize,
) -> Result<[[f64; 3]; 2], MeshError> {
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let normal = cross3(e1, e2);
    let double_area = norm3(normal);
    let scale = norm3(e1) * norm3(e2);

    if !double_area.is_finite() || scale <= 0.0 || double_area <= DEGENERACY_REL_TOL * scale {
        return Err(MeshError::DegenerateCell { cell_index });
    }

    let unit_n = normal.map(|v| v / double_area);
    let inv_area2 = 1.0 / double_area;

    Ok([
        cross3(e2, unit_n).map(|v| v * inv_area2),
        cross3(unit_n, e1).map(|v| v * inv_area2),
    ])
}

/// Element-wise piecewise-constant `P₁` FEM gradient on a 3D tetrahedral [`Mesh`].
///
/// Maps nodal scalar quantities `Q` (such as `Voltage`, `TemperatureDifference`, `Energy`, or
/// `Length`) to cell-wise gradient vectors `Vector<Q::Output, 3, F>` (such as
/// `ElectricFieldStrength`, `TemperatureGradient`, `Force`, or `Number`) while preserving frame
/// `F`. Exact for any affine scalar field.
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `nodal.len() != mesh.vertex_count()`,
/// [`MeshError::NonFiniteCoordinate`] if any input or resulting gradient component is non-finite,
/// [`MeshError::UnsupportedCellKind`] if any cell is not a [`crate::CellKind::Tetrahedron`], or
/// [`MeshError::DegenerateCell`] if a tetrahedron is numerically singular.
pub fn grad_tetrahedral<F, Q>(
    mesh: &Mesh<F>,
    nodal: &[Q],
) -> Result<Vec<Vector<Q::Output, 3, F>>, MeshError>
where
    Q: Coordinate<Scalar = f64> + Div<Length>,
    Q::Output: Coordinate<Scalar = f64>,
{
    check_scalar_slice(nodal, mesh.vertex_count())?;

    let vertices = mesh.vertices();
    let mut out = Vec::with_capacity(mesh.cell_count());

    for (cell_index, cell) in mesh.cells().iter().enumerate() {
        let [i0, i1, i2, i3] = match cell.vertices {
            CellVertices::Tetrahedron(idx) => idx,
            _ => {
                return Err(MeshError::UnsupportedCellKind {
                    expected: "Tetrahedron",
                    actual: cell.kind(),
                });
            }
        };

        let [g1, g2, g3] = tet_barycentric_gradients(
            point_si(vertices[i0]),
            point_si(vertices[i1]),
            point_si(vertices[i2]),
            point_si(vertices[i3]),
            cell_index,
        )?;

        let u0 = nodal[i0].into_si();
        let du1 = nodal[i1].into_si() - u0;
        let du2 = nodal[i2].into_si() - u0;
        let du3 = nodal[i3].into_si() - u0;

        let grad = [
            du1 * g1[0] + du2 * g2[0] + du3 * g3[0],
            du1 * g1[1] + du2 * g2[1] + du3 * g3[1],
            du1 * g1[2] + du2 * g2[2] + du3 * g3[2],
        ];

        if !grad.iter().all(|v| v.is_finite()) {
            return Err(MeshError::NonFiniteCoordinate);
        }

        out.push(Vector::from_array(grad.map(Q::Output::from_si)).assert_frame());
    }

    Ok(out)
}

/// Element-wise piecewise-constant `P₁` FEM divergence on a 3D tetrahedral [`Mesh`].
///
/// Maps nodal framed vector fields `Vector<Q, 3, F>` (such as `CurrentDensity` or `Irradiance`)
/// to cell-wise scalar divergences `Q::Output` (such as `ChargeDensityRate` or
/// `VolumetricPowerDensity`). Exact for any affine vector field.
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `nodal.len() != mesh.vertex_count()`,
/// [`MeshError::NonFiniteCoordinate`] if any input or resulting value is non-finite,
/// [`MeshError::UnsupportedCellKind`] if any cell is not a [`crate::CellKind::Tetrahedron`], or
/// [`MeshError::DegenerateCell`] if a tetrahedron is numerically singular.
pub fn div_tetrahedral<F, Q>(
    mesh: &Mesh<F>,
    nodal: &[Vector<Q, 3, F>],
) -> Result<Vec<Q::Output>, MeshError>
where
    Q: Coordinate<Scalar = f64> + Div<Length>,
    Q::Output: Coordinate<Scalar = f64>,
{
    check_vector_slice(nodal, mesh.vertex_count())?;

    let vertices = mesh.vertices();
    let mut out = Vec::with_capacity(mesh.cell_count());

    for (cell_index, cell) in mesh.cells().iter().enumerate() {
        let [i0, i1, i2, i3] = match cell.vertices {
            CellVertices::Tetrahedron(idx) => idx,
            _ => {
                return Err(MeshError::UnsupportedCellKind {
                    expected: "Tetrahedron",
                    actual: cell.kind(),
                });
            }
        };

        let [g1, g2, g3] = tet_barycentric_gradients(
            point_si(vertices[i0]),
            point_si(vertices[i1]),
            point_si(vertices[i2]),
            point_si(vertices[i3]),
            cell_index,
        )?;

        let f0 = nodal[i0].into_array().map(Coordinate::into_si);
        let f1 = nodal[i1].into_array().map(Coordinate::into_si);
        let f2 = nodal[i2].into_array().map(Coordinate::into_si);
        let f3 = nodal[i3].into_array().map(Coordinate::into_si);

        let div = dot3(sub3(f1, f0), g1) + dot3(sub3(f2, f0), g2) + dot3(sub3(f3, f0), g3);

        if !div.is_finite() {
            return Err(MeshError::NonFiniteCoordinate);
        }

        out.push(Q::Output::from_si(div));
    }

    Ok(out)
}

/// Element-wise piecewise-constant `P₁` FEM curl on a 3D tetrahedral [`Mesh`].
///
/// Maps nodal framed vector fields `Vector<Q, 3, F>` (such as `MagneticFieldStrength`) to
/// cell-wise curl vectors `Vector<Q::Output, 3, F>` (such as `CurrentDensity`) in the same
/// coordinate frame `F`. Exact for any affine vector field.
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `nodal.len() != mesh.vertex_count()`,
/// [`MeshError::NonFiniteCoordinate`] if any input or resulting curl component is non-finite,
/// [`MeshError::UnsupportedCellKind`] if any cell is not a [`crate::CellKind::Tetrahedron`], or
/// [`MeshError::DegenerateCell`] if a tetrahedron is numerically singular.
pub fn curl_tetrahedral<F, Q>(
    mesh: &Mesh<F>,
    nodal: &[Vector<Q, 3, F>],
) -> Result<Vec<Vector<Q::Output, 3, F>>, MeshError>
where
    Q: Coordinate<Scalar = f64> + Div<Length>,
    Q::Output: Coordinate<Scalar = f64>,
{
    check_vector_slice(nodal, mesh.vertex_count())?;

    let vertices = mesh.vertices();
    let mut out = Vec::with_capacity(mesh.cell_count());

    for (cell_index, cell) in mesh.cells().iter().enumerate() {
        let [i0, i1, i2, i3] = match cell.vertices {
            CellVertices::Tetrahedron(idx) => idx,
            _ => {
                return Err(MeshError::UnsupportedCellKind {
                    expected: "Tetrahedron",
                    actual: cell.kind(),
                });
            }
        };

        let [g1, g2, g3] = tet_barycentric_gradients(
            point_si(vertices[i0]),
            point_si(vertices[i1]),
            point_si(vertices[i2]),
            point_si(vertices[i3]),
            cell_index,
        )?;

        let f0 = nodal[i0].into_array().map(Coordinate::into_si);
        let f1 = nodal[i1].into_array().map(Coordinate::into_si);
        let f2 = nodal[i2].into_array().map(Coordinate::into_si);
        let f3 = nodal[i3].into_array().map(Coordinate::into_si);

        let c1 = cross3(g1, sub3(f1, f0));
        let c2 = cross3(g2, sub3(f2, f0));
        let c3 = cross3(g3, sub3(f3, f0));

        let curl = [
            c1[0] + c2[0] + c3[0],
            c1[1] + c2[1] + c3[1],
            c1[2] + c2[2] + c3[2],
        ];

        if !curl.iter().all(|v| v.is_finite()) {
            return Err(MeshError::NonFiniteCoordinate);
        }

        out.push(Vector::from_array(curl.map(Q::Output::from_si)).assert_frame());
    }

    Ok(out)
}

/// Element-wise piecewise-constant `P₁` FEM in-plane gradient on a 2D triangular [`Mesh`].
///
/// For triangles in the XY plane the `z` component of every returned gradient vector is zero.
/// Works identically for arbitrarily oriented 3D surface triangles, returning the tangential
/// surface gradient in frame `F`.
///
/// # Errors
///
/// Returns [`MeshError::FieldLengthMismatch`] if `nodal.len() != mesh.vertex_count()`,
/// [`MeshError::NonFiniteCoordinate`] if any input or resulting component is non-finite,
/// [`MeshError::UnsupportedCellKind`] if any cell is not a [`crate::CellKind::Triangle`], or
/// [`MeshError::DegenerateCell`] if a triangle is numerically singular.
pub fn grad_triangular<F, Q>(
    mesh: &Mesh<F>,
    nodal: &[Q],
) -> Result<Vec<Vector<Q::Output, 3, F>>, MeshError>
where
    Q: Coordinate<Scalar = f64> + Div<Length>,
    Q::Output: Coordinate<Scalar = f64>,
{
    check_scalar_slice(nodal, mesh.vertex_count())?;

    let vertices = mesh.vertices();
    let mut out = Vec::with_capacity(mesh.cell_count());

    for (cell_index, cell) in mesh.cells().iter().enumerate() {
        let [i0, i1, i2] = match cell.vertices {
            CellVertices::Triangle(idx) => idx,
            _ => {
                return Err(MeshError::UnsupportedCellKind {
                    expected: "Triangle",
                    actual: cell.kind(),
                });
            }
        };

        let [g1, g2] = tri_barycentric_gradients(
            point_si(vertices[i0]),
            point_si(vertices[i1]),
            point_si(vertices[i2]),
            cell_index,
        )?;

        let u0 = nodal[i0].into_si();
        let du1 = nodal[i1].into_si() - u0;
        let du2 = nodal[i2].into_si() - u0;

        let grad = [
            du1 * g1[0] + du2 * g2[0],
            du1 * g1[1] + du2 * g2[1],
            du1 * g1[2] + du2 * g2[2],
        ];

        if !grad.iter().all(|v| v.is_finite()) {
            return Err(MeshError::NonFiniteCoordinate);
        }

        out.push(Vector::from_array(grad.map(Q::Output::from_si)).assert_frame());
    }

    Ok(out)
}

/// Exact 3D simplicial Discrete Exterior Calculus (DEC) complex extracted from a conforming
/// tetrahedral [`Mesh`].
///
/// Stores canonically oriented unique edges (`v0 < v1`), unique faces (`v0 < v1 < v2`), and
/// positively oriented tetrahedra together with their exact topological coboundary incidence
/// matrices `d0`, `d1`, `d2` and physical measures (`edge_lengths`, `face_areas`, `cell_volumes`).
///
/// Both pure topological exterior derivatives (`d0_cochain`, `d1_cochain`, `d2_cochain`) and
/// metric-normalized density operators (`grad_edges`, `curl_faces`, `div_cells`) satisfy the exact
/// discrete de Rham sequence `curl(grad(φ)) = 0` and `div(curl(H)) = 0` to machine precision on
/// arbitrary conforming tetrahedral meshes.
pub struct SimplicialComplex<F> {
    vertices: Vec<Point3<F>>,
    edges: Vec<[usize; 2]>,
    faces: Vec<[usize; 3]>,
    tetrahedra: Vec<[usize; 4]>,
    edge_lengths: Vec<Length>,
    face_areas: Vec<Area>,
    cell_volumes: Vec<Volume>,
    d0: Vec<[(usize, i8); 2]>,
    d1: Vec<[(usize, i8); 3]>,
    d2: Vec<[(usize, i8); 4]>,
}

impl<F> Clone for SimplicialComplex<F> {
    fn clone(&self) -> Self {
        Self {
            vertices: self.vertices.clone(),
            edges: self.edges.clone(),
            faces: self.faces.clone(),
            tetrahedra: self.tetrahedra.clone(),
            edge_lengths: self.edge_lengths.clone(),
            face_areas: self.face_areas.clone(),
            cell_volumes: self.cell_volumes.clone(),
            d0: self.d0.clone(),
            d1: self.d1.clone(),
            d2: self.d2.clone(),
        }
    }
}

impl<F> fmt::Debug for SimplicialComplex<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SimplicialComplex")
            .field("vertex_count", &self.vertices.len())
            .field("edge_count", &self.edges.len())
            .field("face_count", &self.faces.len())
            .field("tet_count", &self.tetrahedra.len())
            .finish()
    }
}

impl<F> PartialEq for SimplicialComplex<F> {
    fn eq(&self, other: &Self) -> bool {
        self.vertices == other.vertices
            && self.edges == other.edges
            && self.faces == other.faces
            && self.tetrahedra == other.tetrahedra
            && self.edge_lengths == other.edge_lengths
            && self.face_areas == other.face_areas
            && self.cell_volumes == other.cell_volumes
            && self.d0 == other.d0
            && self.d1 == other.d1
            && self.d2 == other.d2
    }
}

impl<F> SimplicialComplex<F> {
    /// Extract a 3D simplicial complex and its exact coboundary matrices `d0`, `d1`, `d2` from a
    /// conforming tetrahedral [`Mesh`].
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::UnsupportedCellKind`] if any cell is not a
    /// [`crate::CellKind::Tetrahedron`], or [`MeshError::DegenerateCell`] if any tetrahedron,
    /// face, or edge is numerically singular.
    pub fn from_tetrahedral_mesh(mesh: &Mesh<F>) -> Result<Self, MeshError> {
        let vertices = Vec::from(mesh.vertices());
        let mut edges = Vec::new();
        let mut faces = Vec::new();
        let mut tetrahedra = Vec::with_capacity(mesh.cell_count());
        let mut edge_lengths = Vec::new();
        let mut face_areas = Vec::new();
        let mut cell_volumes = Vec::with_capacity(mesh.cell_count());
        let mut d0 = Vec::new();
        let mut d1 = Vec::new();
        let mut d2 = Vec::with_capacity(mesh.cell_count());

        let mut edge_map: BTreeMap<[usize; 2], usize> = BTreeMap::new();
        let mut face_map: BTreeMap<[usize; 3], usize> = BTreeMap::new();

        for (cell_index, cell) in mesh.cells().iter().enumerate() {
            let raw = match cell.vertices {
                CellVertices::Tetrahedron(idx) => idx,
                _ => {
                    return Err(MeshError::UnsupportedCellKind {
                        expected: "Tetrahedron",
                        actual: cell.kind(),
                    });
                }
            };

            let mut sorted = raw;
            sorted.sort_unstable();
            let [a, b, c, d] = sorted;

            let signed_vol = tet_signed_volume_si(
                point_si(vertices[a]),
                point_si(vertices[b]),
                point_si(vertices[c]),
                point_si(vertices[d]),
            )
            .ok_or(MeshError::DegenerateCell { cell_index })?;

            let tet_sign: i8 = if signed_vol > 0.0 { 1 } else { -1 };
            let oriented = if signed_vol > 0.0 {
                [a, b, c, d]
            } else {
                [a, b, d, c]
            };

            let tet_faces = [[b, c, d], [a, c, d], [a, b, d], [a, b, c]];
            let mut face_ids = [0_usize; 4];

            for (slot, face_verts) in tet_faces.into_iter().enumerate() {
                let face_id = match face_map.entry(face_verts) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        let [fx, fy, fz] = face_verts;
                        let face_edges = [[fy, fz], [fx, fz], [fx, fy]];
                        let mut edge_ids = [0_usize; 3];

                        for (e_slot, edge_verts) in face_edges.into_iter().enumerate() {
                            let edge_id = match edge_map.entry(edge_verts) {
                                Entry::Occupied(e_entry) => *e_entry.get(),
                                Entry::Vacant(e_entry) => {
                                    let [u, v] = edge_verts;
                                    let len =
                                        norm3(sub3(point_si(vertices[v]), point_si(vertices[u])));

                                    if !len.is_finite() || len <= 0.0 {
                                        return Err(MeshError::DegenerateCell { cell_index });
                                    }

                                    let id = edges.len();
                                    e_entry.insert(id);
                                    edges.push(edge_verts);
                                    edge_lengths.push(Length::from_si(len));
                                    d0.push([(u, -1), (v, 1)]);
                                    id
                                }
                            };

                            edge_ids[e_slot] = edge_id;
                        }

                        let area = triangle_area_si(
                            point_si(vertices[fx]),
                            point_si(vertices[fy]),
                            point_si(vertices[fz]),
                        )
                        .ok_or(MeshError::DegenerateCell { cell_index })?;

                        let id = faces.len();
                        entry.insert(id);
                        faces.push(face_verts);
                        face_areas.push(Area::from_si(area));
                        d1.push([(edge_ids[0], 1), (edge_ids[1], -1), (edge_ids[2], 1)]);
                        id
                    }
                };

                face_ids[slot] = face_id;
            }

            tetrahedra.push(oriented);
            cell_volumes.push(Volume::from_si(Magnitude::abs(signed_vol)));
            d2.push([
                (face_ids[0], tet_sign),
                (face_ids[1], -tet_sign),
                (face_ids[2], tet_sign),
                (face_ids[3], -tet_sign),
            ]);
        }

        Ok(Self {
            vertices,
            edges,
            faces,
            tetrahedra,
            edge_lengths,
            face_areas,
            cell_volumes,
            d0,
            d1,
            d2,
        })
    }

    /// Borrow all mesh vertices in frame `F`.
    #[inline]
    pub fn vertices(&self) -> &[Point3<F>] {
        &self.vertices
    }

    /// Borrow all canonically oriented unique edges `[u, v]` (`u < v`).
    #[inline]
    pub fn edges(&self) -> &[[usize; 2]] {
        &self.edges
    }

    /// Borrow all canonically oriented unique triangular faces `[a, b, c]` (`a < b < c`).
    #[inline]
    pub fn faces(&self) -> &[[usize; 3]] {
        &self.faces
    }

    /// Borrow all positively-oriented tetrahedra `[v0, v1, v2, v3]`.
    #[inline]
    pub fn tetrahedra(&self) -> &[[usize; 4]] {
        &self.tetrahedra
    }

    /// Physical lengths of all unique edges.
    #[inline]
    pub fn edge_lengths(&self) -> &[Length] {
        &self.edge_lengths
    }

    /// Physical areas of all unique faces.
    #[inline]
    pub fn face_areas(&self) -> &[Area] {
        &self.face_areas
    }

    /// Physical volumes of all tetrahedra.
    #[inline]
    pub fn cell_volumes(&self) -> &[Volume] {
        &self.cell_volumes
    }

    /// Sparse incidence rows of the 0-to-1 coboundary operator `d0` (edges × vertices).
    #[inline]
    pub fn d0_incidence(&self) -> &[[(usize, i8); 2]] {
        &self.d0
    }

    /// Sparse incidence rows of the 1-to-2 coboundary operator `d1` (faces × edges).
    #[inline]
    pub fn d1_incidence(&self) -> &[[(usize, i8); 3]] {
        &self.d1
    }

    /// Sparse incidence rows of the 2-to-3 coboundary operator `d2` (tetrahedra × faces).
    #[inline]
    pub fn d2_incidence(&self) -> &[[(usize, i8); 4]] {
        &self.d2
    }

    /// Midpoint of edge `edge_idx` in frame `F`.
    pub fn edge_midpoint(&self, edge_idx: usize) -> Option<Point3<F>> {
        let [u, v] = *self.edges.get(edge_idx)?;
        let pu = point_si(self.vertices[u]);
        let pv = point_si(self.vertices[v]);

        Some(point_from_si([
            f64::midpoint(pu[0], pv[0]),
            f64::midpoint(pu[1], pv[1]),
            f64::midpoint(pu[2], pv[2]),
        ]))
    }

    /// Unit tangent vector pointing from `u` to `v` along edge `edge_idx` in frame `F`.
    pub fn edge_tangent(&self, edge_idx: usize) -> Option<Vector<f64, 3, F>> {
        let [u, v] = *self.edges.get(edge_idx)?;
        let diff = sub3(point_si(self.vertices[v]), point_si(self.vertices[u]));
        let len = self.edge_lengths[edge_idx].into_si();

        Some(Vector::from_array(diff.map(|c| c / len)).assert_frame())
    }

    /// Centroid of triangular face `face_idx` in frame `F`.
    pub fn face_centroid(&self, face_idx: usize) -> Option<Point3<F>> {
        let [a, b, c] = *self.faces.get(face_idx)?;
        let pa = point_si(self.vertices[a]);
        let pb = point_si(self.vertices[b]);
        let pc = point_si(self.vertices[c]);

        Some(point_from_si([
            (pa[0] + pb[0] + pc[0]) / 3.0,
            (pa[1] + pb[1] + pc[1]) / 3.0,
            (pa[2] + pb[2] + pc[2]) / 3.0,
        ]))
    }

    /// Right-handed unit normal of canonically oriented face `face_idx` (`[a, b, c]`, `a < b < c`)
    /// in frame `F`.
    pub fn face_normal(&self, face_idx: usize) -> Option<Vector<f64, 3, F>> {
        let [a, b, c] = *self.faces.get(face_idx)?;
        let pa = point_si(self.vertices[a]);
        let pb = point_si(self.vertices[b]);
        let pc = point_si(self.vertices[c]);
        let n = cross3(sub3(pb, pa), sub3(pc, pa));
        let double_area = 2.0 * self.face_areas[face_idx].into_si();

        Some(Vector::from_array(n.map(|v| v / double_area)).assert_frame())
    }

    /// Topological coboundary `d0`: edge differences `f[v] - f[u]` for a 0-cochain on vertices.
    ///
    /// Preserves the integrated quantity kind `Q` (for example, `Voltage` at vertices maps to
    /// `Voltage` drops along oriented edges).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `vertex_values.len() != self.vertices().len()`
    /// or [`MeshError::NonFiniteCoordinate`] if any entry or difference is non-finite.
    pub fn d0_cochain<Q>(&self, vertex_values: &[Q]) -> Result<Vec<Q>, MeshError>
    where
        Q: Coordinate<Scalar = f64>,
    {
        check_scalar_slice(vertex_values, self.vertices.len())?;

        let mut out = Vec::with_capacity(self.edges.len());

        for &[(u, su), (v, sv)] in &self.d0 {
            let val = f64::from(su) * vertex_values[u].into_si()
                + f64::from(sv) * vertex_values[v].into_si();

            if !val.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            out.push(Q::from_si(val));
        }

        Ok(out)
    }

    /// Topological coboundary `d1`: oriented loop sums `Σ_{e ∈ ∂f} sign(f, e) * c[e]` on faces.
    ///
    /// Satisfies `d1_cochain(&d0_cochain(&phi)?) == 0` identically for every finite 0-cochain.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `edge_values.len() != self.edges().len()`
    /// or [`MeshError::NonFiniteCoordinate`] if any entry or sum is non-finite.
    pub fn d1_cochain<Q>(&self, edge_values: &[Q]) -> Result<Vec<Q>, MeshError>
    where
        Q: Coordinate<Scalar = f64>,
    {
        check_scalar_slice(edge_values, self.edges.len())?;

        let mut out = Vec::with_capacity(self.faces.len());

        for row in &self.d1 {
            let mut sum = 0.0_f64;

            for &(edge_idx, sign) in row {
                sum += f64::from(sign) * edge_values[edge_idx].into_si();
            }

            if !sum.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            out.push(Q::from_si(sum));
        }

        Ok(out)
    }

    /// Topological coboundary `d2`: oriented boundary sums `Σ_{f ∈ ∂K} sign(K, f) * c[f]` on
    /// tetrahedra.
    ///
    /// Satisfies `d2_cochain(&d1_cochain(&alpha)?) == 0` identically for every finite 1-cochain.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `face_values.len() != self.faces().len()`
    /// or [`MeshError::NonFiniteCoordinate`] if any entry or sum is non-finite.
    pub fn d2_cochain<Q>(&self, face_values: &[Q]) -> Result<Vec<Q>, MeshError>
    where
        Q: Coordinate<Scalar = f64>,
    {
        check_scalar_slice(face_values, self.faces.len())?;

        let mut out = Vec::with_capacity(self.tetrahedra.len());

        for row in &self.d2 {
            let mut sum = 0.0_f64;

            for &(face_idx, sign) in row {
                sum += f64::from(sign) * face_values[face_idx].into_si();
            }

            if !sum.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            out.push(Q::from_si(sum));
        }

        Ok(out)
    }

    /// Integrate edge-aligned tangential field densities over edge lengths (`edge_field[e] * L_e`).
    ///
    /// Maps for example `ElectricFieldStrength` → `Voltage` or `MagneticFieldStrength` → `Current`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `edge_fields.len() != self.edges().len()`
    /// or [`MeshError::NonFiniteCoordinate`] if any entry or product is non-finite.
    pub fn integrate_edges<Q>(&self, edge_fields: &[Q]) -> Result<Vec<Q::Output>, MeshError>
    where
        Q: Coordinate<Scalar = f64> + Mul<Length>,
        Q::Output: Coordinate<Scalar = f64>,
    {
        check_scalar_slice(edge_fields, self.edges.len())?;

        let mut out = Vec::with_capacity(self.edges.len());

        for (&field, &len) in edge_fields.iter().zip(&self.edge_lengths) {
            let integral = field.into_si() * len.into_si();

            if !integral.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            out.push(Q::Output::from_si(integral));
        }

        Ok(out)
    }

    /// Integrate face-normal flux densities over face areas (`face_flux[f] * A_f`).
    ///
    /// Maps for example `CurrentDensity` → `Current`, `Irradiance` → `Power`, or
    /// `MagneticFluxDensity` → `MagneticFlux`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `face_fluxes.len() != self.faces().len()`
    /// or [`MeshError::NonFiniteCoordinate`] if any entry or product is non-finite.
    pub fn integrate_faces<Q>(&self, face_fluxes: &[Q]) -> Result<Vec<Q::Output>, MeshError>
    where
        Q: Coordinate<Scalar = f64> + Mul<Area>,
        Q::Output: Coordinate<Scalar = f64>,
    {
        check_scalar_slice(face_fluxes, self.faces.len())?;

        let mut out = Vec::with_capacity(self.faces.len());

        for (&flux, &area) in face_fluxes.iter().zip(&self.face_areas) {
            let integral = flux.into_si() * area.into_si();

            if !integral.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            out.push(Q::Output::from_si(integral));
        }

        Ok(out)
    }

    /// Metric-normalized discrete gradient along oriented edges: `(f[v1] - f[v0]) / L_e`.
    ///
    /// Maps for example `Voltage` → `ElectricFieldStrength`, `Current` (magnetic scalar potential)
    /// → `MagneticFieldStrength`, or `TemperatureDifference` → `TemperatureGradient`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `vertex_values.len() != self.vertices().len()`
    /// or [`MeshError::NonFiniteCoordinate`] if any input or result is non-finite.
    pub fn grad_edges<Q>(&self, vertex_values: &[Q]) -> Result<Vec<Q::Output>, MeshError>
    where
        Q: Coordinate<Scalar = f64> + Div<Length>,
        Q::Output: Coordinate<Scalar = f64>,
    {
        check_scalar_slice(vertex_values, self.vertices.len())?;

        let mut out = Vec::with_capacity(self.edges.len());

        for (&[u, v], &len) in self.edges.iter().zip(&self.edge_lengths) {
            let val = (vertex_values[v].into_si() - vertex_values[u].into_si()) / len.into_si();

            if !val.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            out.push(Q::Output::from_si(val));
        }

        Ok(out)
    }

    /// Metric-normalized discrete curl on oriented triangular faces:
    /// `(1 / A_f) * Σ_{e ∈ ∂f} sign(f, e) * edge_field[e] * L_e`.
    ///
    /// Maps for example `MagneticFieldStrength` on edges to normal `CurrentDensity` on faces.
    /// Satisfies `curl_faces(&grad_edges(&phi)?) == 0` to machine precision on any tetrahedral
    /// mesh.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `edge_fields.len() != self.edges().len()`
    /// or [`MeshError::NonFiniteCoordinate`] if any input or result is non-finite.
    pub fn curl_faces<Q>(&self, edge_fields: &[Q]) -> Result<Vec<Q::Output>, MeshError>
    where
        Q: Coordinate<Scalar = f64> + Div<Length>,
        Q::Output: Coordinate<Scalar = f64>,
    {
        check_scalar_slice(edge_fields, self.edges.len())?;

        let mut out = Vec::with_capacity(self.faces.len());

        for (row, &area) in self.d1.iter().zip(&self.face_areas) {
            let mut circulation = 0.0_f64;

            for &(edge_idx, sign) in row {
                circulation += f64::from(sign)
                    * edge_fields[edge_idx].into_si()
                    * self.edge_lengths[edge_idx].into_si();
            }

            let val = circulation / area.into_si();

            if !val.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            out.push(Q::Output::from_si(val));
        }

        Ok(out)
    }

    /// Metric-normalized discrete divergence on tetrahedra:
    /// `(1 / V_K) * Σ_{f ∈ ∂K} sign(K, f) * face_flux[f] * A_f`.
    ///
    /// Maps for example `CurrentDensity` → `ChargeDensityRate` and `Irradiance` →
    /// `VolumetricPowerDensity`. Satisfies `div_cells(&curl_faces(&h)?) == 0` to machine
    /// precision on any tetrahedral mesh.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if `face_fluxes.len() != self.faces().len()`
    /// or [`MeshError::NonFiniteCoordinate`] if any input or result is non-finite.
    pub fn div_cells<Q>(&self, face_fluxes: &[Q]) -> Result<Vec<Q::Output>, MeshError>
    where
        Q: Coordinate<Scalar = f64> + Div<Length>,
        Q::Output: Coordinate<Scalar = f64>,
    {
        check_scalar_slice(face_fluxes, self.faces.len())?;

        let mut out = Vec::with_capacity(self.tetrahedra.len());

        for (row, &vol) in self.d2.iter().zip(&self.cell_volumes) {
            let mut flux_sum = 0.0_f64;

            for &(face_idx, sign) in row {
                flux_sum += f64::from(sign)
                    * face_fluxes[face_idx].into_si()
                    * self.face_areas[face_idx].into_si();
            }

            let val = flux_sum / vol.into_si();

            if !val.is_finite() {
                return Err(MeshError::NonFiniteCoordinate);
            }

            out.push(Q::Output::from_si(val));
        }

        Ok(out)
    }
}

/// Scalar 0-cochain field defined on the `(nx + 1, ny + 1, nz + 1)` nodes of a
/// [`StructuredGrid3D`] in frame `F`.
pub struct NodalScalarField<Q, F> {
    nx_nodes: usize,
    ny_nodes: usize,
    nz_nodes: usize,
    values: Vec<Q>,
    frame: PhantomData<fn() -> F>,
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
    nx: usize,
    ny: usize,
    nz: usize,
    values: Vec<Q>,
    frame: PhantomData<fn() -> F>,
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
    nx: usize,
    ny: usize,
    nz: usize,
    x: Vec<Q>,
    y: Vec<Q>,
    z: Vec<Q>,
    frame: PhantomData<fn() -> F>,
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
}

/// Face-staggered normal flux field on a 3D Yee grid of `(nx, ny, nz)` cells in frame `F`.
///
/// Component storage shapes:
/// - `x`-faces: `(nx + 1, ny, nz)`
/// - `y`-faces: `(nx, ny + 1, nz)`
/// - `z`-faces: `(nx, ny, nz + 1)`
pub struct StaggeredFaceField<Q, F> {
    nx: usize,
    ny: usize,
    nz: usize,
    x: Vec<Q>,
    y: Vec<Q>,
    z: Vec<Q>,
    frame: PhantomData<fn() -> F>,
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
}

impl<F> StructuredGrid3D<F> {
    /// Staggered 3D Yee-grid gradient mapping a nodal scalar field to an edge-staggered vector
    /// field in the same frame `F`.
    ///
    /// Maps for example `Voltage` → `ElectricFieldStrength`, `TemperatureDifference` →
    /// `TemperatureGradient`, or `Current` → `MagneticFieldStrength`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if the total node count does not match,
    /// [`MeshError::InvalidGridDimensions`] if the 3D node shape does not match
    /// `(nx + 1, ny + 1, nz + 1)`, or [`MeshError::NonFiniteCoordinate`] if any input or result is
    /// non-finite.
    pub fn grad_staggered<Q>(
        &self,
        nodal: &NodalScalarField<Q, F>,
    ) -> Result<StaggeredEdgeField<Q::Output, F>, MeshError>
    where
        Q: Coordinate<Scalar = f64> + Div<Length>,
        Q::Output: Coordinate<Scalar = f64>,
    {
        let nx = self.nx();
        let ny = self.ny();
        let nz = self.nz();
        let expected_dims = (nx + 1, ny + 1, nz + 1);
        let expected_len = expected_dims.0 * expected_dims.1 * expected_dims.2;

        if nodal.values.len() != expected_len {
            return Err(MeshError::FieldLengthMismatch {
                expected: expected_len,
                actual: nodal.values.len(),
            });
        }

        if nodal.dims() != expected_dims {
            return Err(MeshError::InvalidGridDimensions);
        }

        check_scalar_slice(&nodal.values, expected_len)?;

        let dx = self.dx().into_si();
        let dy = self.dy().into_si();
        let dz = self.dz().into_si();
        let phi = &nodal.values;
        let nx1 = nx + 1;
        let ny1 = ny + 1;

        let mut gx = Vec::with_capacity(nx * ny1 * (nz + 1));

        for k in 0..=nz {
            for j in 0..=ny {
                for i in 0..nx {
                    let v1 = phi[idx3(i + 1, j, k, nx1, ny1)].into_si();
                    let v0 = phi[idx3(i, j, k, nx1, ny1)].into_si();
                    let val = (v1 - v0) / dx;

                    if !val.is_finite() {
                        return Err(MeshError::NonFiniteCoordinate);
                    }

                    gx.push(Q::Output::from_si(val));
                }
            }
        }

        let mut gy = Vec::with_capacity(nx1 * ny * (nz + 1));

        for k in 0..=nz {
            for j in 0..ny {
                for i in 0..=nx {
                    let v1 = phi[idx3(i, j + 1, k, nx1, ny1)].into_si();
                    let v0 = phi[idx3(i, j, k, nx1, ny1)].into_si();
                    let val = (v1 - v0) / dy;

                    if !val.is_finite() {
                        return Err(MeshError::NonFiniteCoordinate);
                    }

                    gy.push(Q::Output::from_si(val));
                }
            }
        }

        let mut gz = Vec::with_capacity(nx1 * ny1 * nz);

        for k in 0..nz {
            for j in 0..=ny {
                for i in 0..=nx {
                    let v1 = phi[idx3(i, j, k + 1, nx1, ny1)].into_si();
                    let v0 = phi[idx3(i, j, k, nx1, ny1)].into_si();
                    let val = (v1 - v0) / dz;

                    if !val.is_finite() {
                        return Err(MeshError::NonFiniteCoordinate);
                    }

                    gz.push(Q::Output::from_si(val));
                }
            }
        }

        Ok(StaggeredEdgeField {
            nx,
            ny,
            nz,
            x: gx,
            y: gy,
            z: gz,
            frame: PhantomData,
        })
    }

    /// Staggered 3D Yee-grid curl mapping an edge-staggered vector field to a face-staggered
    /// normal flux field in the same frame `F`.
    ///
    /// Maps for example `MagneticFieldStrength` → `CurrentDensity`. Satisfies
    /// `curl_staggered(&grad_staggered(&phi)?) == 0` to machine precision across every face.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `edges.grid_dims() != (nx, ny, nz)`,
    /// [`MeshError::FieldLengthMismatch`] if any edge array has mismatched length, or
    /// [`MeshError::NonFiniteCoordinate`] if any input or result is non-finite.
    pub fn curl_staggered<Q>(
        &self,
        edges: &StaggeredEdgeField<Q, F>,
    ) -> Result<StaggeredFaceField<Q::Output, F>, MeshError>
    where
        Q: Coordinate<Scalar = f64> + Div<Length>,
        Q::Output: Coordinate<Scalar = f64>,
    {
        let nx = self.nx();
        let ny = self.ny();
        let nz = self.nz();

        if edges.grid_dims() != (nx, ny, nz) {
            return Err(MeshError::InvalidGridDimensions);
        }

        let nx1 = nx + 1;
        let ny1 = ny + 1;
        let nz1 = nz + 1;

        check_scalar_slice(&edges.x, nx * ny1 * nz1)?;
        check_scalar_slice(&edges.y, nx1 * ny * nz1)?;
        check_scalar_slice(&edges.z, nx1 * ny1 * nz)?;

        let dx = self.dx().into_si();
        let dy = self.dy().into_si();
        let dz = self.dz().into_si();

        let mut cx = Vec::with_capacity(nx1 * ny * nz);

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..=nx {
                    let dhz_dy = (edges.z[idx3(i, j + 1, k, nx1, ny1)].into_si()
                        - edges.z[idx3(i, j, k, nx1, ny1)].into_si())
                        / dy;
                    let dhy_dz = (edges.y[idx3(i, j, k + 1, nx1, ny)].into_si()
                        - edges.y[idx3(i, j, k, nx1, ny)].into_si())
                        / dz;
                    let val = dhz_dy - dhy_dz;

                    if !val.is_finite() {
                        return Err(MeshError::NonFiniteCoordinate);
                    }

                    cx.push(Q::Output::from_si(val));
                }
            }
        }

        let mut cy = Vec::with_capacity(nx * ny1 * nz);

        for k in 0..nz {
            for j in 0..=ny {
                for i in 0..nx {
                    let dhx_dz = (edges.x[idx3(i, j, k + 1, nx, ny1)].into_si()
                        - edges.x[idx3(i, j, k, nx, ny1)].into_si())
                        / dz;
                    let dhz_dx = (edges.z[idx3(i + 1, j, k, nx1, ny1)].into_si()
                        - edges.z[idx3(i, j, k, nx1, ny1)].into_si())
                        / dx;
                    let val = dhx_dz - dhz_dx;

                    if !val.is_finite() {
                        return Err(MeshError::NonFiniteCoordinate);
                    }

                    cy.push(Q::Output::from_si(val));
                }
            }
        }

        let mut cz = Vec::with_capacity(nx * ny * nz1);

        for k in 0..=nz {
            for j in 0..ny {
                for i in 0..nx {
                    let dhy_dx = (edges.y[idx3(i + 1, j, k, nx1, ny)].into_si()
                        - edges.y[idx3(i, j, k, nx1, ny)].into_si())
                        / dx;
                    let dhx_dy = (edges.x[idx3(i, j + 1, k, nx, ny1)].into_si()
                        - edges.x[idx3(i, j, k, nx, ny1)].into_si())
                        / dy;
                    let val = dhy_dx - dhx_dy;

                    if !val.is_finite() {
                        return Err(MeshError::NonFiniteCoordinate);
                    }

                    cz.push(Q::Output::from_si(val));
                }
            }
        }

        Ok(StaggeredFaceField {
            nx,
            ny,
            nz,
            x: cx,
            y: cy,
            z: cz,
            frame: PhantomData,
        })
    }

    /// Staggered 3D Yee-grid divergence mapping a face-staggered normal flux field to a
    /// cell-centered scalar density field in the same frame `F`.
    ///
    /// Maps for example `CurrentDensity` → `ChargeDensityRate` and `Irradiance` →
    /// `VolumetricPowerDensity`. Satisfies `div_staggered(&curl_staggered(&h)?) == 0` to machine
    /// precision across every cell.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `faces.grid_dims() != (nx, ny, nz)`,
    /// [`MeshError::FieldLengthMismatch`] if any face array has mismatched length, or
    /// [`MeshError::NonFiniteCoordinate`] if any input or result is non-finite.
    pub fn div_staggered<Q>(
        &self,
        faces: &StaggeredFaceField<Q, F>,
    ) -> Result<CellScalarField<Q::Output, F>, MeshError>
    where
        Q: Coordinate<Scalar = f64> + Div<Length>,
        Q::Output: Coordinate<Scalar = f64>,
    {
        let nx = self.nx();
        let ny = self.ny();
        let nz = self.nz();

        if faces.grid_dims() != (nx, ny, nz) {
            return Err(MeshError::InvalidGridDimensions);
        }

        let nx1 = nx + 1;
        let ny1 = ny + 1;
        let nz1 = nz + 1;

        check_scalar_slice(&faces.x, nx1 * ny * nz)?;
        check_scalar_slice(&faces.y, nx * ny1 * nz)?;
        check_scalar_slice(&faces.z, nx * ny * nz1)?;

        let dx = self.dx().into_si();
        let dy = self.dy().into_si();
        let dz = self.dz().into_si();

        let mut values = Vec::with_capacity(nx * ny * nz);

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let dfx_dx = (faces.x[idx3(i + 1, j, k, nx1, ny)].into_si()
                        - faces.x[idx3(i, j, k, nx1, ny)].into_si())
                        / dx;
                    let dfy_dy = (faces.y[idx3(i, j + 1, k, nx, ny1)].into_si()
                        - faces.y[idx3(i, j, k, nx, ny1)].into_si())
                        / dy;
                    let dfz_dz = (faces.z[idx3(i, j, k + 1, nx, ny)].into_si()
                        - faces.z[idx3(i, j, k, nx, ny)].into_si())
                        / dz;
                    let val = dfx_dx + dfy_dy + dfz_dz;

                    if !val.is_finite() {
                        return Err(MeshError::NonFiniteCoordinate);
                    }

                    values.push(Q::Output::from_si(val));
                }
            }
        }

        Ok(CellScalarField {
            nx,
            ny,
            nz,
            values,
            frame: PhantomData,
        })
    }
}

#[cfg(feature = "serde")]
mod serde_fields {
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
}
