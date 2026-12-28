//! Exact 3D simplicial Discrete Exterior Calculus (DEC) complex and coboundary operators.

use alloc::collections::BTreeMap;
use alloc::collections::btree_map::Entry;
use alloc::vec::Vec;
use core::fmt;
use core::ops::{Div, Mul};

use thaum::f64::{Area, Length, Volume};
use thaum::{Coordinate, Magnitude, Vector};
use thaum_geometry::Point3;

use crate::mesh::{
    CellVertices, Mesh, MeshError, cross3, norm3, point_from_si, point_si, sub3,
    tet_signed_volume_si, triangle_area_si,
};

use super::check_scalar_slice;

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
