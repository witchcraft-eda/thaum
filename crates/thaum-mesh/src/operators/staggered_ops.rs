//! Staggered 3D Yee-grid differential operators on [`StructuredGrid3D`], including zero-allocation
//! cache-blocked in-place stencil kernels (`grad_staggered_into`, `curl_staggered_into`,
//! `div_staggered_into`).

use core::ops::Div;

use thaum::Coordinate;
use thaum::f64::Length;

use crate::mesh::{MeshError, StructuredGrid3D};

use super::staggered_fields::{
    CellScalarField, NodalScalarField, StaggeredEdgeField, StaggeredFaceField,
};
use super::{check_scalar_slice, idx3};

/// L1-friendly cache-blocking tile depth along the `k` axis.
const YEE_TILE_K: usize = 8;

/// L1-friendly cache-blocking tile height along the `j` axis.
const YEE_TILE_J: usize = 16;

/// Contiguous 4-wide unrolled stencil `dst[i] = (hi[i] - lo[i]) / step`, returning `true` if any
/// computed output is non-finite. Preserves exact IEEE-754 bit parity with scalar `(v1 - v0) / h`.
#[inline]
fn diff_div_row<Q, R>(lo: &[Q], hi: &[Q], step: f64, dst: &mut [R]) -> bool
where
    Q: Coordinate<Scalar = f64>,
    R: Coordinate<Scalar = f64>,
{
    let mut bad = false;

    let (lo_chunks, lo_rem) = lo.as_chunks::<4>();
    let (hi_chunks, hi_rem) = hi.as_chunks::<4>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();

    for ((lc, hc), dc) in lo_chunks
        .iter()
        .zip(hi_chunks.iter())
        .zip(dst_chunks.iter_mut())
    {
        let v0 = (hc[0].into_si() - lc[0].into_si()) / step;
        let v1 = (hc[1].into_si() - lc[1].into_si()) / step;
        let v2 = (hc[2].into_si() - lc[2].into_si()) / step;
        let v3 = (hc[3].into_si() - lc[3].into_si()) / step;

        bad |= !v0.is_finite() | !v1.is_finite() | !v2.is_finite() | !v3.is_finite();

        dc[0] = R::from_si(v0);
        dc[1] = R::from_si(v1);
        dc[2] = R::from_si(v2);
        dc[3] = R::from_si(v3);
    }

    for ((l, h), d) in lo_rem.iter().zip(hi_rem.iter()).zip(dst_rem.iter_mut()) {
        let v = (h.into_si() - l.into_si()) / step;
        bad |= !v.is_finite();
        *d = R::from_si(v);
    }

    bad
}

/// Contiguous 4-wide unrolled curl stencil
/// `dst[i] = (a_hi[i] - a_lo[i]) / step_a - (b_hi[i] - b_lo[i]) / step_b`,
/// returning `true` if any computed output is non-finite. Preserves exact IEEE-754 bit parity.
#[inline]
#[allow(clippy::too_many_arguments)]
fn curl_diff_row<Q, R>(
    a_lo: &[Q],
    a_hi: &[Q],
    step_a: f64,
    b_lo: &[Q],
    b_hi: &[Q],
    step_b: f64,
    dst: &mut [R],
) -> bool
where
    Q: Coordinate<Scalar = f64>,
    R: Coordinate<Scalar = f64>,
{
    let mut bad = false;

    let (al_c, al_r) = a_lo.as_chunks::<4>();
    let (ah_c, ah_r) = a_hi.as_chunks::<4>();
    let (bl_c, bl_r) = b_lo.as_chunks::<4>();
    let (bh_c, bh_r) = b_hi.as_chunks::<4>();
    let (d_c, d_r) = dst.as_chunks_mut::<4>();

    for ((((al, ah), bl), bh), dc) in al_c
        .iter()
        .zip(ah_c.iter())
        .zip(bl_c.iter())
        .zip(bh_c.iter())
        .zip(d_c.iter_mut())
    {
        let v0 = (ah[0].into_si() - al[0].into_si()) / step_a
            - (bh[0].into_si() - bl[0].into_si()) / step_b;
        let v1 = (ah[1].into_si() - al[1].into_si()) / step_a
            - (bh[1].into_si() - bl[1].into_si()) / step_b;
        let v2 = (ah[2].into_si() - al[2].into_si()) / step_a
            - (bh[2].into_si() - bl[2].into_si()) / step_b;
        let v3 = (ah[3].into_si() - al[3].into_si()) / step_a
            - (bh[3].into_si() - bl[3].into_si()) / step_b;

        bad |= !v0.is_finite() | !v1.is_finite() | !v2.is_finite() | !v3.is_finite();

        dc[0] = R::from_si(v0);
        dc[1] = R::from_si(v1);
        dc[2] = R::from_si(v2);
        dc[3] = R::from_si(v3);
    }

    for ((((al, ah), bl), bh), d) in al_r
        .iter()
        .zip(ah_r.iter())
        .zip(bl_r.iter())
        .zip(bh_r.iter())
        .zip(d_r.iter_mut())
    {
        let v = (ah.into_si() - al.into_si()) / step_a - (bh.into_si() - bl.into_si()) / step_b;
        bad |= !v.is_finite();
        *d = R::from_si(v);
    }

    bad
}

/// Contiguous 4-wide unrolled divergence stencil
/// `dst[i] = (x_hi - x_lo)/dx + (y_hi - y_lo)/dy + (z_hi - z_lo)/dz`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn div_row<Q, R>(
    x_lo: &[Q],
    x_hi: &[Q],
    dx: f64,
    y_lo: &[Q],
    y_hi: &[Q],
    dy: f64,
    z_lo: &[Q],
    z_hi: &[Q],
    dz: f64,
    dst: &mut [R],
) -> bool
where
    Q: Coordinate<Scalar = f64>,
    R: Coordinate<Scalar = f64>,
{
    let mut bad = false;

    let (xl_c, xl_r) = x_lo.as_chunks::<4>();
    let (xh_c, xh_r) = x_hi.as_chunks::<4>();
    let (yl_c, yl_r) = y_lo.as_chunks::<4>();
    let (yh_c, yh_r) = y_hi.as_chunks::<4>();
    let (zl_c, zl_r) = z_lo.as_chunks::<4>();
    let (zh_c, zh_r) = z_hi.as_chunks::<4>();
    let (d_c, d_r) = dst.as_chunks_mut::<4>();

    for ((((((xl, xh), yl), yh), zl), zh), dc) in xl_c
        .iter()
        .zip(xh_c.iter())
        .zip(yl_c.iter())
        .zip(yh_c.iter())
        .zip(zl_c.iter())
        .zip(zh_c.iter())
        .zip(d_c.iter_mut())
    {
        let v0 = (xh[0].into_si() - xl[0].into_si()) / dx
            + (yh[0].into_si() - yl[0].into_si()) / dy
            + (zh[0].into_si() - zl[0].into_si()) / dz;
        let v1 = (xh[1].into_si() - xl[1].into_si()) / dx
            + (yh[1].into_si() - yl[1].into_si()) / dy
            + (zh[1].into_si() - zl[1].into_si()) / dz;
        let v2 = (xh[2].into_si() - xl[2].into_si()) / dx
            + (yh[2].into_si() - yl[2].into_si()) / dy
            + (zh[2].into_si() - zl[2].into_si()) / dz;
        let v3 = (xh[3].into_si() - xl[3].into_si()) / dx
            + (yh[3].into_si() - yl[3].into_si()) / dy
            + (zh[3].into_si() - zl[3].into_si()) / dz;

        bad |= !v0.is_finite() | !v1.is_finite() | !v2.is_finite() | !v3.is_finite();

        dc[0] = R::from_si(v0);
        dc[1] = R::from_si(v1);
        dc[2] = R::from_si(v2);
        dc[3] = R::from_si(v3);
    }

    for ((((((xl, xh), yl), yh), zl), zh), d) in xl_r
        .iter()
        .zip(xh_r.iter())
        .zip(yl_r.iter())
        .zip(yh_r.iter())
        .zip(zl_r.iter())
        .zip(zh_r.iter())
        .zip(d_r.iter_mut())
    {
        let v = (xh.into_si() - xl.into_si()) / dx
            + (yh.into_si() - yl.into_si()) / dy
            + (zh.into_si() - zl.into_si()) / dz;
        bad |= !v.is_finite();
        *d = R::from_si(v);
    }

    bad
}

impl<F> StructuredGrid3D<F> {
    /// Zero-allocation cache-blocked in-place staggered 3D Yee-grid gradient mapping `nodal` into
    /// pre-allocated edge-staggered field `out`.
    ///
    /// Produces results bit-for-bit identical to [`Self::grad_staggered`] while avoiding per-call
    /// heap allocations (`alloc_count == 0`) and keeping `(k, j)` slabs hot in L1 cache.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::FieldLengthMismatch`] if the nodal or output edge slice lengths do
    /// not match the grid, [`MeshError::InvalidGridDimensions`] if `nodal` or `out` dimensions do
    /// not match `(nx, ny, nz)`, or [`MeshError::NonFiniteCoordinate`] if any input or computed
    /// gradient value is non-finite.
    pub fn grad_staggered_into<Q>(
        &self,
        nodal: &NodalScalarField<Q, F>,
        out: &mut StaggeredEdgeField<Q::Output, F>,
    ) -> Result<(), MeshError>
    where
        Q: Coordinate<Scalar = f64> + Div<Length>,
        Q::Output: Coordinate<Scalar = f64>,
    {
        let nx = self.nx();
        let ny = self.ny();
        let nz = self.nz();
        let nx1 = nx + 1;
        let ny1 = ny + 1;
        let nz1 = nz + 1;

        let expected_dims = (nx1, ny1, nz1);
        let expected_len = nx1 * ny1 * nz1;

        if nodal.values.len() != expected_len {
            return Err(MeshError::FieldLengthMismatch {
                expected: expected_len,
                actual: nodal.values.len(),
            });
        }

        if nodal.dims() != expected_dims || out.grid_dims() != (nx, ny, nz) {
            return Err(MeshError::InvalidGridDimensions);
        }

        let ex = nx * ny1 * nz1;
        let ey = nx1 * ny * nz1;
        let ez = nx1 * ny1 * nz;

        if out.x.len() != ex {
            return Err(MeshError::FieldLengthMismatch {
                expected: ex,
                actual: out.x.len(),
            });
        }

        if out.y.len() != ey {
            return Err(MeshError::FieldLengthMismatch {
                expected: ey,
                actual: out.y.len(),
            });
        }

        if out.z.len() != ez {
            return Err(MeshError::FieldLengthMismatch {
                expected: ez,
                actual: out.z.len(),
            });
        }

        check_scalar_slice(&nodal.values, expected_len)?;

        let dx = self.dx().into_si();
        let dy = self.dy().into_si();
        let dz = self.dz().into_si();
        let phi = &nodal.values;

        let mut any_bad = false;
        let mut k0 = 0_usize;

        while k0 < nz1 {
            let k_end = (k0 + YEE_TILE_K).min(nz1);
            let mut j0 = 0_usize;

            while j0 < ny1 {
                let j_end = (j0 + YEE_TILE_J).min(ny1);

                for k in k0..k_end {
                    for j in j0..j_end {
                        let p_base = idx3(0, j, k, nx1, ny1);

                        // x-edges: (nx, ny + 1, nz + 1)
                        let gx_base = idx3(0, j, k, nx, ny1);
                        any_bad |= diff_div_row(
                            &phi[p_base..p_base + nx],
                            &phi[p_base + 1..p_base + 1 + nx],
                            dx,
                            &mut out.x[gx_base..gx_base + nx],
                        );

                        // y-edges: (nx + 1, ny, nz + 1)
                        if j < ny {
                            let p_j1 = idx3(0, j + 1, k, nx1, ny1);
                            let gy_base = idx3(0, j, k, nx1, ny);
                            any_bad |= diff_div_row(
                                &phi[p_base..p_base + nx1],
                                &phi[p_j1..p_j1 + nx1],
                                dy,
                                &mut out.y[gy_base..gy_base + nx1],
                            );
                        }

                        // z-edges: (nx + 1, ny + 1, nz)
                        if k < nz {
                            let p_k1 = idx3(0, j, k + 1, nx1, ny1);
                            let gz_base = idx3(0, j, k, nx1, ny1);
                            any_bad |= diff_div_row(
                                &phi[p_base..p_base + nx1],
                                &phi[p_k1..p_k1 + nx1],
                                dz,
                                &mut out.z[gz_base..gz_base + nx1],
                            );
                        }
                    }
                }

                j0 = j_end;
            }

            k0 = k_end;
        }

        if any_bad {
            return Err(MeshError::NonFiniteCoordinate);
        }

        Ok(())
    }

    /// Zero-allocation cache-blocked in-place staggered 3D Yee-grid curl mapping `edges` into
    /// pre-allocated face-staggered field `out`.
    ///
    /// Produces results bit-for-bit identical to [`Self::curl_staggered`] while avoiding per-call
    /// heap allocations (`alloc_count == 0`) and keeping `(k, j)` slabs hot in L1 cache.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `edges` or `out` grid dimensions do not
    /// match `(nx, ny, nz)`, [`MeshError::FieldLengthMismatch`] if any edge or face array has a
    /// mismatched length, or [`MeshError::NonFiniteCoordinate`] if any input or result is
    /// non-finite.
    pub fn curl_staggered_into<Q>(
        &self,
        edges: &StaggeredEdgeField<Q, F>,
        out: &mut StaggeredFaceField<Q::Output, F>,
    ) -> Result<(), MeshError>
    where
        Q: Coordinate<Scalar = f64> + Div<Length>,
        Q::Output: Coordinate<Scalar = f64>,
    {
        let nx = self.nx();
        let ny = self.ny();
        let nz = self.nz();

        if edges.grid_dims() != (nx, ny, nz) || out.grid_dims() != (nx, ny, nz) {
            return Err(MeshError::InvalidGridDimensions);
        }

        let nx1 = nx + 1;
        let ny1 = ny + 1;
        let nz1 = nz + 1;

        check_scalar_slice(&edges.x, nx * ny1 * nz1)?;
        check_scalar_slice(&edges.y, nx1 * ny * nz1)?;
        check_scalar_slice(&edges.z, nx1 * ny1 * nz)?;

        let fx = nx1 * ny * nz;
        let fy = nx * ny1 * nz;
        let fz = nx * ny * nz1;

        if out.x.len() != fx {
            return Err(MeshError::FieldLengthMismatch {
                expected: fx,
                actual: out.x.len(),
            });
        }

        if out.y.len() != fy {
            return Err(MeshError::FieldLengthMismatch {
                expected: fy,
                actual: out.y.len(),
            });
        }

        if out.z.len() != fz {
            return Err(MeshError::FieldLengthMismatch {
                expected: fz,
                actual: out.z.len(),
            });
        }

        let dx = self.dx().into_si();
        let dy = self.dy().into_si();
        let dz = self.dz().into_si();

        let mut any_bad = false;
        let mut k0 = 0_usize;

        while k0 < nz1 {
            let k_end = (k0 + YEE_TILE_K).min(nz1);
            let mut j0 = 0_usize;

            while j0 < ny1 {
                let j_end = (j0 + YEE_TILE_J).min(ny1);

                for k in k0..k_end {
                    for j in j0..j_end {
                        // x-faces: (nx + 1, ny, nz): (dhz/dy) - (dhy/dz)
                        if k < nz && j < ny {
                            let z_j0 = idx3(0, j, k, nx1, ny1);
                            let z_j1 = idx3(0, j + 1, k, nx1, ny1);
                            let y_k0 = idx3(0, j, k, nx1, ny);
                            let y_k1 = idx3(0, j, k + 1, nx1, ny);
                            let cx_base = idx3(0, j, k, nx1, ny);

                            any_bad |= curl_diff_row(
                                &edges.z[z_j0..z_j0 + nx1],
                                &edges.z[z_j1..z_j1 + nx1],
                                dy,
                                &edges.y[y_k0..y_k0 + nx1],
                                &edges.y[y_k1..y_k1 + nx1],
                                dz,
                                &mut out.x[cx_base..cx_base + nx1],
                            );
                        }

                        // y-faces: (nx, ny + 1, nz): (dhx/dz) - (dhz/dx)
                        if k < nz {
                            let x_k0 = idx3(0, j, k, nx, ny1);
                            let x_k1 = idx3(0, j, k + 1, nx, ny1);
                            let z_i0 = idx3(0, j, k, nx1, ny1);
                            let cy_base = idx3(0, j, k, nx, ny1);

                            any_bad |= curl_diff_row(
                                &edges.x[x_k0..x_k0 + nx],
                                &edges.x[x_k1..x_k1 + nx],
                                dz,
                                &edges.z[z_i0..z_i0 + nx],
                                &edges.z[z_i0 + 1..z_i0 + 1 + nx],
                                dx,
                                &mut out.y[cy_base..cy_base + nx],
                            );
                        }

                        // z-faces: (nx, ny, nz + 1): (dhy/dx) - (dhx/dy)
                        if j < ny {
                            let y_i0 = idx3(0, j, k, nx1, ny);
                            let x_j0 = idx3(0, j, k, nx, ny1);
                            let x_j1 = idx3(0, j + 1, k, nx, ny1);
                            let cz_base = idx3(0, j, k, nx, ny);

                            any_bad |= curl_diff_row(
                                &edges.y[y_i0..y_i0 + nx],
                                &edges.y[y_i0 + 1..y_i0 + 1 + nx],
                                dx,
                                &edges.x[x_j0..x_j0 + nx],
                                &edges.x[x_j1..x_j1 + nx],
                                dy,
                                &mut out.z[cz_base..cz_base + nx],
                            );
                        }
                    }
                }

                j0 = j_end;
            }

            k0 = k_end;
        }

        if any_bad {
            return Err(MeshError::NonFiniteCoordinate);
        }

        Ok(())
    }

    /// Zero-allocation cache-blocked in-place staggered 3D Yee-grid divergence mapping `faces`
    /// into pre-allocated cell-centered field `out`.
    ///
    /// Produces results bit-for-bit identical to [`Self::div_staggered`] while avoiding per-call
    /// heap allocations (`alloc_count == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidGridDimensions`] if `faces` or `out` dimensions do not match
    /// `(nx, ny, nz)`, [`MeshError::FieldLengthMismatch`] if any face or cell array has a
    /// mismatched length, or [`MeshError::NonFiniteCoordinate`] if any input or result is
    /// non-finite.
    pub fn div_staggered_into<Q>(
        &self,
        faces: &StaggeredFaceField<Q, F>,
        out: &mut CellScalarField<Q::Output, F>,
    ) -> Result<(), MeshError>
    where
        Q: Coordinate<Scalar = f64> + Div<Length>,
        Q::Output: Coordinate<Scalar = f64>,
    {
        let nx = self.nx();
        let ny = self.ny();
        let nz = self.nz();

        if faces.grid_dims() != (nx, ny, nz) || out.dims() != (nx, ny, nz) {
            return Err(MeshError::InvalidGridDimensions);
        }

        let nx1 = nx + 1;
        let ny1 = ny + 1;
        let nz1 = nz + 1;

        check_scalar_slice(&faces.x, nx1 * ny * nz)?;
        check_scalar_slice(&faces.y, nx * ny1 * nz)?;
        check_scalar_slice(&faces.z, nx * ny * nz1)?;

        let expected_cells = nx * ny * nz;

        if out.values.len() != expected_cells {
            return Err(MeshError::FieldLengthMismatch {
                expected: expected_cells,
                actual: out.values.len(),
            });
        }

        let dx = self.dx().into_si();
        let dy = self.dy().into_si();
        let dz = self.dz().into_si();

        let mut any_bad = false;
        let mut k0 = 0_usize;

        while k0 < nz {
            let k_end = (k0 + YEE_TILE_K).min(nz);
            let mut j0 = 0_usize;

            while j0 < ny {
                let j_end = (j0 + YEE_TILE_J).min(ny);

                for k in k0..k_end {
                    for j in j0..j_end {
                        let fx_base = idx3(0, j, k, nx1, ny);
                        let fy_j0 = idx3(0, j, k, nx, ny1);
                        let fy_j1 = idx3(0, j + 1, k, nx, ny1);
                        let fz_k0 = idx3(0, j, k, nx, ny);
                        let fz_k1 = idx3(0, j, k + 1, nx, ny);
                        let dst_base = idx3(0, j, k, nx, ny);

                        any_bad |= div_row(
                            &faces.x[fx_base..fx_base + nx],
                            &faces.x[fx_base + 1..fx_base + 1 + nx],
                            dx,
                            &faces.y[fy_j0..fy_j0 + nx],
                            &faces.y[fy_j1..fy_j1 + nx],
                            dy,
                            &faces.z[fz_k0..fz_k0 + nx],
                            &faces.z[fz_k1..fz_k1 + nx],
                            dz,
                            &mut out.values[dst_base..dst_base + nx],
                        );
                    }
                }

                j0 = j_end;
            }

            k0 = k_end;
        }

        if any_bad {
            return Err(MeshError::NonFiniteCoordinate);
        }

        Ok(())
    }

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
        let mut out = StaggeredEdgeField::zeros_for_grid(self);
        self.grad_staggered_into(nodal, &mut out)?;
        Ok(out)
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
        let mut out = StaggeredFaceField::zeros_for_grid(self);
        self.curl_staggered_into(edges, &mut out)?;
        Ok(out)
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
        let mut out = CellScalarField::zeros_for_grid(self);
        self.div_staggered_into(faces, &mut out)?;
        Ok(out)
    }
}
