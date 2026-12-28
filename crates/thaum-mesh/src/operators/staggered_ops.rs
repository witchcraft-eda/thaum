//! Staggered 3D Yee-grid differential operators on [`StructuredGrid3D`].

use alloc::vec::Vec;
use core::marker::PhantomData;
use core::ops::Div;

use thaum::Coordinate;
use thaum::f64::Length;

use crate::mesh::{MeshError, StructuredGrid3D};

use super::staggered_fields::{
    CellScalarField, NodalScalarField, StaggeredEdgeField, StaggeredFaceField,
};
use super::{check_scalar_slice, idx3};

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
