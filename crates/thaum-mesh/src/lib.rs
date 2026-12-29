#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![forbid(unsafe_code)]
//! Unit- and frame-checked 1D/2D/3D meshes and discrete differential operators.
//!
//! `thaum-mesh` pairs validated structured and unstructured finite-element meshes with
//! compile-time physical quantity and coordinate-frame checking across:
//!
//! - **Meshes** ([`Mesh`], [`StructuredGrid1D`], [`StructuredGrid2D`], [`StructuredGrid3D`]) with
//!   [`CellKind::Segment`], [`CellKind::Triangle`], [`CellKind::Quad`], [`CellKind::Tetrahedron`],
//!   and [`CellKind::Hexahedron`] elements, region tags ([`RegionId`]), and boundary groups
//!   ([`BoundaryTag`]).
//! - **Continuous `P₁` FEM element operators** ([`grad_tetrahedral`], [`div_tetrahedral`],
//!   [`curl_tetrahedral`], [`grad_triangular`]).
//! - **Exact 3D simplicial Discrete Exterior Calculus** ([`SimplicialComplex`]) with canonical
//!   coboundary incidence operators (`d0`, `d1`, `d2`) and metric-normalized `grad_edges`,
//!   `curl_faces`, and `div_cells` satisfying `curl(grad(φ)) = 0` and `div(curl(H)) = 0` to
//!   machine precision on arbitrary conforming tetrahedral meshes.
//! - **3D staggered Yee-grid operators** (`grad_staggered`, `curl_staggered`, `div_staggered` on
//!   [`StructuredGrid3D`]) operating on [`NodalScalarField`], [`StaggeredEdgeField`],
//!   [`StaggeredFaceField`], and [`CellScalarField`].
//! - **2.5D-to-3D layer-stack extrusion** ([`extrude`], [`Polygon2D`],
//!   [`extrude_polygon_to_tetrahedra`], [`extrude_rectilinear_stack`], and
//!   [`check_watertight_surface`]) building watertight, conforming, positively oriented 3D
//!   tetrahedral meshes from polygonal mask layers and multi-layer PDK stacks.
//!
//! - **Pure-Rust 2D CDT, 3D Bowyer–Watson tetrahedralization & Rivara refinement** ([`generate`],
//!   [`triangulate_cdt_2d`], [`tetrahedralize_point_cloud_3d`], [`tetrahedralize_surface_plc_3d`],
//!   [`mesh_pdk_layer_stack_3d`], [`exude_slivers_3d`], [`refine_triangles_rivara`], and
//!   [`refine_tetrahedra_rivara`]) with exact Shewchuk geometric predicates and zero external
//!   meshing binaries.
//! - **Discrete Exterior Calculus & 3D `H^1` / `H(curl)` / `H(div)` finite elements** ([`fem`],
//!   [`H1Order`], [`NedelecOrder`], [`DecHodgeStars`], [`AmsOperatorData`], [`SparseCsrMatrix`],
//!   and Hiptmair–Xu `AMS` discrete gradient/prolongation export) for spurious-mode-free 3D
//!   Maxwell EM and electro-thermal FEM.
//!
//! # Quick start
//!
//! ```
//! use thaum_geometry::f64::*;
//! use thaum_mesh::{RegionId, SimplicialComplex, StructuredGrid3D, grad_tetrahedral};
//!
//! struct World;
//! impl Frame for World {}
//!
//! let grid = StructuredGrid3D::<World>::uniform(
//!     Point3::origin(),
//!     1.0 * meter,
//!     1.0 * meter,
//!     1.0 * meter,
//!     2,
//!     2,
//!     2,
//! )?;
//! let mesh = grid.into_tetrahedral_mesh(RegionId(0));
//!
//! let nodal: Vec<Voltage> = mesh
//!     .vertices()
//!     .iter()
//!     .map(|p| {
//!         let [x, y, z] = p.coordinates().into_array();
//!         (3.0 * x.in_unit(meter) - 2.0 * y.in_unit(meter) + 5.0 * z.in_unit(meter)) * volt
//!     })
//!     .collect();
//! let grad_v: Vec<Vector3<ElectricFieldStrength, World>> = grad_tetrahedral(&mesh, &nodal)?;
//! for g in grad_v {
//!     assert!((g[0] - 3.0 * volt_per_meter).abs() < 1e-12 * volt_per_meter);
//!     assert!((g[1] + 2.0 * volt_per_meter).abs() < 1e-12 * volt_per_meter);
//!     assert!((g[2] - 5.0 * volt_per_meter).abs() < 1e-12 * volt_per_meter);
//! }
//!
//! let complex = SimplicialComplex::from_tetrahedral_mesh(&mesh)?;
//! let psi: Vec<Current> = (0..complex.vertices().len())
//!     .map(|i| ((i as f64) * (i as f64) * 0.3 - 1.3) * ampere)
//!     .collect();
//! let h: Vec<MagneticFieldStrength> = complex.grad_edges(&psi)?;
//! let j: Vec<CurrentDensity> = complex.curl_faces(&h)?;
//! assert!(j.iter().all(|v| v.abs() < 1e-12 * ampere_per_square_meter));
//! # Ok::<(), thaum_mesh::MeshError>(())
//! ```
//!
//! # Compile-time frame and unit safety
//!
//! Passing a field expressed in `FrameB` to an operator on a `Mesh<FrameA>` fails to compile:
//!
//! ```compile_fail
//! use thaum_geometry::f64::*;
//! use thaum_mesh::{RegionId, StructuredGrid3D, div_tetrahedral};
//!
//! struct FrameA;
//! impl Frame for FrameA {}
//!
//! struct FrameB;
//! impl Frame for FrameB {}
//!
//! let grid = StructuredGrid3D::<FrameA>::uniform(
//!     Point3::origin(),
//!     1.0 * meter,
//!     1.0 * meter,
//!     1.0 * meter,
//!     1,
//!     1,
//!     1,
//! )
//! .unwrap();
//! let mesh = grid.into_tetrahedral_mesh(RegionId(0));
//! let field: Vec<Vector3<CurrentDensity, FrameB>> =
//!     vec![FrameB::vector([1.0, 0.0, 0.0] * ampere_per_square_meter); mesh.vertex_count()];
//! let _ = div_tetrahedral(&mesh, &field);
//! ```
//!
//! Assigning `grad_tetrahedral` on `Voltage` (`ElectricFieldStrength`) to `CurrentDensity` fails
//! to compile:
//!
//! ```compile_fail
//! use thaum_geometry::f64::*;
//! use thaum_mesh::{RegionId, StructuredGrid3D, grad_tetrahedral};
//!
//! struct World;
//! impl Frame for World {}
//!
//! let grid = StructuredGrid3D::<World>::uniform(
//!     Point3::origin(),
//!     1.0 * meter,
//!     1.0 * meter,
//!     1.0 * meter,
//!     1,
//!     1,
//!     1,
//! )
//! .unwrap();
//! let mesh = grid.into_tetrahedral_mesh(RegionId(0));
//! let voltages = vec![1.0 * volt; mesh.vertex_count()];
//! let _wrong: Vec<Vector3<CurrentDensity, World>> = grad_tetrahedral(&mesh, &voltages).unwrap();
//! ```
//!
//! Assigning `div_tetrahedral` on `CurrentDensity` (`ChargeDensityRate`) to
//! `ElectricFieldStrength` fails to compile:
//!
//! ```compile_fail
//! use thaum_geometry::f64::*;
//! use thaum_mesh::{RegionId, StructuredGrid3D, div_tetrahedral};
//!
//! struct World;
//! impl Frame for World {}
//!
//! let grid = StructuredGrid3D::<World>::uniform(
//!     Point3::origin(),
//!     1.0 * meter,
//!     1.0 * meter,
//!     1.0 * meter,
//!     1,
//!     1,
//!     1,
//! )
//! .unwrap();
//! let mesh = grid.into_tetrahedral_mesh(RegionId(0));
//! let current_density =
//!     vec![World::vector([1.0, 0.0, 0.0] * ampere_per_square_meter); mesh.vertex_count()];
//! let _wrong: Vec<ElectricFieldStrength> = div_tetrahedral(&mesh, &current_density).unwrap();
//! ```
//!
//! Assigning `curl_tetrahedral` on `MagneticFieldStrength` (`CurrentDensity`) to
//! `ElectricFieldStrength` fails to compile:
//!
//! ```compile_fail
//! use thaum_geometry::f64::*;
//! use thaum_mesh::{RegionId, StructuredGrid3D, curl_tetrahedral};
//!
//! struct World;
//! impl Frame for World {}
//!
//! let grid = StructuredGrid3D::<World>::uniform(
//!     Point3::origin(),
//!     1.0 * meter,
//!     1.0 * meter,
//!     1.0 * meter,
//!     1,
//!     1,
//!     1,
//! )
//! .unwrap();
//! let mesh = grid.into_tetrahedral_mesh(RegionId(0));
//! let h_field = vec![World::vector([1.0, 0.0, 0.0] * ampere_per_meter); mesh.vertex_count()];
//! let _wrong: Vec<Vector3<ElectricFieldStrength, World>> =
//!     curl_tetrahedral(&mesh, &h_field).unwrap();
//! ```
//!
//! Mixing frames between a `StructuredGrid3D<FrameA>` and a `NodalScalarField<Voltage, FrameB>`
//! also fails to compile:
//!
//! ```compile_fail
//! use thaum_geometry::f64::*;
//! use thaum_mesh::{NodalScalarField, StructuredGrid3D};
//!
//! struct FrameA;
//! impl Frame for FrameA {}
//!
//! struct FrameB;
//! impl Frame for FrameB {}
//!
//! let grid = StructuredGrid3D::<FrameA>::uniform(
//!     Point3::origin(),
//!     1.0 * meter,
//!     1.0 * meter,
//!     1.0 * meter,
//!     1,
//!     1,
//!     1,
//! )
//! .unwrap();
//! let field = NodalScalarField::<Voltage, FrameB>::new(2, 2, 2, vec![0.0 * volt; 8]).unwrap();
//! let _ = grid.grad_staggered(&field);
//! ```

extern crate alloc;
#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub mod amr;
pub mod extrude;
pub mod fem;
pub mod generate;
mod mesh;
mod operators;
pub mod reorder;

pub use amr::{
    AmrDofSpace, AmrQuadCell, AmrQuadMesh, AmrStrategy, FaceAdjacency, FaceNeighbor, HpAmrConfig,
    HpAmrResult, HpAmrSolver, HpAmrStepReport, KellyEstimate, QuadSide, dorfler_mark,
    estimate_kelly_residual_error, estimate_legendre_smoothness, mark_for_coarsening,
};
pub use extrude::{
    BoundaryTopologyReport, LayerExtrusionSpec, Polygon2D, RectMaskBox, StackLayerSpec,
    check_watertight_surface, extrude_polygon_to_tetrahedra, extrude_rectilinear_stack,
    triangulate_polygon_2d,
};
pub use fem::{
    AmsOperatorData, AoSoAWorkspace, CgReport, ColoringDistance, CooBuilder, DecHodgeStars,
    ElementColoring, ElementGeoAoSoA, GllRule1D, H1Order, HexSpectralMesh,
    IdentitySpectralPreconditioner, JacobiSpectralPreconditioner, LobpcgOptions, LobpcgReport,
    LorBackend, LorPreconditioner2D, LorPreconditioner3D, NedelecOrder, QuadSpectralMesh,
    SparseCsrMatrix, SpdPreconditioner, SpectralElementOperator2D, SpectralElementOperator3D,
    SpectralLinearOperator, SpectralPreconditioner, SumFactorWorkspace, TetGeometry, TetQuadPoint,
    TetQuadratureOrder, assemble_dec_hodge_stars, assemble_h1_load, assemble_h1_stiffness_and_mass,
    assemble_nedelec_curl_curl_and_mass, assemble_nedelec_load,
    assemble_raviart_thomas_div_and_mass, assemble_raviart_thomas_load, assemble_spectral_load_2d,
    assemble_spectral_load_3d, build_ams_operator_data, color_elements_by_shared_dofs,
    color_elements_by_shared_dofs_flat, solve_generalized_spd_eigen, solve_generalized_spd_lobpcg,
    solve_spd_cg, solve_spd_pcg, solve_spectral_pcg, solve_spectral_pcg_into,
    spectral_solution_errors_2d, spectral_solution_errors_3d, symmetric_tridiag_eigen,
};
#[cfg(feature = "linalg")]
pub use fem::{
    GemmstoneAmsReport, GemmstoneSolveReport, gemmstone_to_sparse_csr,
    solve_curl_curl_gemmstone_ams, solve_curl_curl_gemmstone_ams_with_options,
    solve_spd_gemmstone_amg, solve_spd_gemmstone_amg_with_options, sparse_csr_to_gemmstone,
};
pub use generate::{
    Cdt2dDomain, Cdt2dOptions, Cdt2dResult, PdkStackLayer3D, RefinementOptions, RefinementReport,
    SurfacePlc3D, TetGenOptions, TetGenResult, TetMeshQualityReport, TetQuality,
    TriMeshQualityReport, TriQuality, exude_slivers_3d, incircle2d_exact, insphere3d_exact,
    mesh_pdk_layer_stack_3d, orient2d_exact, orient3d_exact, refine_tetrahedra_rivara,
    refine_triangles_rivara, tet_quality_report, tetrahedralize_point_cloud_3d,
    tetrahedralize_surface_plc_3d, tri_quality_report, triangulate_cdt_2d,
};
pub use mesh::{
    BoundaryFace, BoundaryTag, BoundaryVertices, Cell, CellKind, CellVertices, Mesh, MeshError,
    RegionId, StructuredGrid1D, StructuredGrid2D, StructuredGrid3D,
};
pub use operators::{
    CellScalarField, NodalScalarField, SimplicialComplex, StaggeredEdgeField, StaggeredFaceField,
    curl_tetrahedral, div_tetrahedral, grad_tetrahedral, grad_triangular,
};
pub use reorder::{
    BandwidthStats, ReorderedMesh, bandwidth_stats, hilbert_key_2d, hilbert_key_3d,
    invert_permutation, morton_key_3d, permute_csr_symmetric, renumber_hilbert_2d,
    renumber_hilbert_3d, renumber_mesh_hilbert, renumber_morton_3d, renumber_rcm_csr,
};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}
