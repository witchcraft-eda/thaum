# thaum-mesh

Unit- and frame-checked 1D/2D/3D structured and unstructured meshes with discrete differential
operators for finite-element, discrete exterior calculus (DEC), and staggered Yee-grid physics.

## Features

- **Validated meshes (`Mesh<F>`)** with framed `Point3<F>` vertices (`Length` coordinates),
  stack-allocated connectivity for `Segment`, `Triangle`, `Quad`, `Tetrahedron`, and `Hexahedron`
  cells, material region IDs (`RegionId`), and boundary face tags (`BoundaryTag`).
- **Structured grid builders (`StructuredGrid1D<F>`, `StructuredGrid2D<F>`,
  `StructuredGrid3D<F>`)** with quad, triangle, hexahedral, and conforming 6-tetrahedron Kuhn
  decompositions.
- **Continuous `P₁` FEM element operators** (`grad_tetrahedral`, `div_tetrahedral`,
  `curl_tetrahedral`, `grad_triangular`) preserving physical units (`Voltage -> ElectricFieldStrength`,
  `TemperatureDifference -> TemperatureGradient`, `CurrentDensity -> ChargeDensityRate`,
  `Irradiance -> VolumetricPowerDensity`, `MagneticFieldStrength -> CurrentDensity`) and frames.
- **Exact 3D Simplicial DEC (`SimplicialComplex<F>`)** providing topological coboundary operators
  (`d0_cochain`, `d1_cochain`, `d2_cochain`) and metric-normalized `grad_edges`, `curl_faces`, and
  `div_cells` satisfying exact discrete de Rham identities (`curl(grad(φ)) = 0`, `div(curl(H)) = 0`)
  to machine precision.
- **3D staggered Yee-grid operators** (`grad_staggered`, `curl_staggered`, `div_staggered`) over
  `NodalScalarField`, `StaggeredEdgeField`, `StaggeredFaceField`, and `CellScalarField`.
- **`no_std` + `alloc`**, `#![forbid(unsafe_code)]`, optional `serde` support.

## Example

```rust
use thaum_geometry::f64::*;
use thaum_mesh::{
    NodalScalarField, RegionId, StaggeredEdgeField, StructuredGrid3D, curl_tetrahedral,
};

struct World;
impl Frame for World {}

fn main() -> Result<(), thaum_mesh::MeshError> {
    let grid = StructuredGrid3D::<World>::uniform(
        Point3::origin(),
        0.5 * meter,
        0.25 * meter,
        0.2 * meter,
        2,
        2,
        2,
    )?;

    // Exact de Rham identities on the 3D Yee grid: curl(grad(psi)) = 0 and div(curl(H)) = 0.
    let psi = NodalScalarField::from_grid_fn(&grid, |p| {
        let [x, y, z] = p.coordinates().into_array();
        (x.in_unit(meter) * y.in_unit(meter) + z.in_unit(meter)) * ampere
    });
    let h_grad = grid.grad_staggered(&psi)?;
    let j_curl = grid.curl_staggered(&h_grad)?;
    assert!(j_curl.x().iter().all(|v| v.abs() < 1e-14 * ampere_per_square_meter));
    assert!(j_curl.y().iter().all(|v| v.abs() < 1e-14 * ampere_per_square_meter));
    assert!(j_curl.z().iter().all(|v| v.abs() < 1e-14 * ampere_per_square_meter));

    let h = StaggeredEdgeField::from_grid_fn(&grid, |p| {
        let [x, y, z] = p.coordinates().into_array();
        World::vector(
            [-y.in_unit(meter), x.in_unit(meter), z.in_unit(meter)] * ampere_per_meter,
        )
    });
    let j = grid.curl_staggered(&h)?;
    let div_j = grid.div_staggered(&j)?;
    assert!(div_j.values().iter().all(|v| v.abs() < 1e-14 * ampere_per_cubic_meter));

    // P1 tetrahedral curl recovers constant current density J = (0, 0, 2) A/m^2.
    let mesh = grid.into_tetrahedral_mesh(RegionId(1));
    let h_nodal: Vec<Vector3<MagneticFieldStrength, World>> = mesh
        .vertices()
        .iter()
        .map(|p| {
            let [x, y, _] = p.coordinates().into_array();
            World::vector([-y.in_unit(meter), x.in_unit(meter), 0.0] * ampere_per_meter)
        })
        .collect();
    let j_tet = curl_tetrahedral(&mesh, &h_nodal)?;
    assert!(j_tet
        .iter()
        .all(|v| (v[2] - 2.0 * ampere_per_square_meter).abs() < 1e-12 * ampere_per_square_meter));
    Ok(())
}
```
