//! Element-wise piecewise-constant `P₁` finite-element differential operators on tetrahedral
//! and triangular meshes.

use alloc::vec::Vec;
use core::ops::Div;

use thaum::f64::Length;
use thaum::{Coordinate, Magnitude, Vector};

use crate::mesh::{
    CellVertices, DEGENERACY_REL_TOL, Mesh, MeshError, cross3, dot3, norm3, point_si, sub3,
};

use super::{check_scalar_slice, check_vector_slice};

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
