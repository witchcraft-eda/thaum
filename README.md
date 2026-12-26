# Thaum

Thaum is a typed physical quantities and dimensional analysis library for Rust.

Values are stored in canonical SI units in `f64` or `f32` with compile-time dimensional checking, distinct nominal kinds (`Energy` vs. `Torque`, `Frequency` vs. `Activity`, `AbsorbedDose` vs. `EquivalentDose`), and affine torsors for absolute temperatures, pressures, and framed spatial points. The core crate supports `#![no_std]` (with optional `alloc`) and is verified against BIPM SI (2019) / NIST CODATA 2022 constants, JCGM 100:2008 (GUM) Annex H uncertainty propagation benchmarks, a compile-fail type-safety matrix, and written technical proof notes.

```toml
[dependencies]
thaum = "0.2"
```

```rust
use thaum::f64::*;

let supply = 3.3 * volt;
let load: Resistance = "2.2 kΩ".parse().unwrap();
let draw: Current = supply / load;
let heat: Power = supply * draw;

assert_eq!(format!("{:.2}", draw.display_in(milliampere)), "1.50 mA");
assert_eq!(format!("{:.2}", heat.display_si()), "4.95 mW");
```

## Features

Only `std` is enabled by default to keep the dependency footprint small. Disable default features for `#![no_std]` support (adding `alloc` when needed), enable `full` for the complete first-party and interchange companion suite (including `d-si`, `arrow`, `parquet`, `spectral`, and `exact`), or pick individual modules. Optional external geometry/serialization adapters (`euclid`, `nalgebra`, `num-traits`, and `serde`) remain opt-in and are not enabled by `full`.

| Feature | What it provides |
| :--- | :--- |
| `std` | *(default)* Core quantities, SPICE/SI/UCUM parsing, exact `i64` `dbu` bridge, engineering packs, `DynQuantity`, readings, grids, and CODATA 2022 constants |
| `alloc` | Allocation-backed parsing, UCUM, `axis` formatters & strip grouping, catalogs, and Unicode/LaTeX/engineering formatting without `std` |
| `exact` | Exact rational/decimal/π unit-scale metadata for deferred rounding |
| `num-traits` | `num-traits` implementations on core quantities |
| `linear` | Complex quantities, frames, fixed-size vectors, matrices, and small solves |
| `model` | `QuantitySpace`, `StateSpace`, `LinearMap`, and their derive/declarative macros |
| `arrays` | Runtime vectors, matrices, and strided views |
| `autodiff` | Forward-mode (`Dual`, `Jet`, `HyperDual`, Jacobians, Hessians, Lie-group `SO(3)`/`SE(3)` seeding), typed reverse-mode (`TypedReverseTape`, `ReverseWorkspace`), and finite differences |
| `expr` | Compiled `#![no_std]` + `alloc` dimensional expression AST (`TypedExpr`) with parse-time unit inference, algebraic simplification, symbolic differentiation, Signal Temporal Logic (`STL`) quantitative robustness (`StlFormula`), and exact `i128` rational Buckingham $\Pi$ solver |
| `geometry` | Frame-checked 2D/3D points, `SO(2)`/`SO(3)`/`SE(2)`/`SE(3)` `exp`/`log`/BCH/splines, dual quaternions, spatial twists/wrenches, and `FrameTree` |
| `interval` | Outward-rounded enclosures, certified univariate/multivariate Taylor Models (`TypedTaylorModel`, `MultiTaylorModel`), 1D Interval Newton, batch arithmetic, and Krawczyk linear bounds (with `linalg-dense`) |
| `linalg-dense` | Typed dense LU, QR, SVD, least-squares solvers, and residual reports (`std`) |
| `linalg-sparse` | Typed sparse and iterative linear solvers, partitioned operators, and residual reports (`std`) |
| `linalg` | Both `linalg-dense` and `linalg-sparse` |
| `materials` | Foundry `#![no_std]` material laws: Cu/Al/W resistivity + RRR + skin depth + Huray/Hammerstad roughness, causal Djordjevic–Sarkar dielectrics (`SiO2`, low-$\kappa$, FR-4, Rogers) with Kramers–Kronig verification, and Si/SiGe/GaN thermal conductivity $\kappa(T)$ + Varshni bandgap $E_g(T)$ |
| `mesh` | Typed 1D/2D/3D continuum meshes, 2.5D-to-3D layer-stack extrusion, pure-Rust 2D CDT & 3D Bowyer–Watson tetrahedralization + sliver exudation + Rivara refinement (`generate`), `SimplicialComplex` DEC, `H^1`/`H(curl)` Nédélec (1st/2nd order)/`H(div)` Raviart–Thomas FEM + Hiptmair–Xu `AMS` export (`fem`), and staggered Yee-grid operators |
| `series` | Typed waveforms (`Trace`), `CornerSeries` PVT/Monte Carlo bands, 4-tuple glitch-exact `WaveformPyramid` LOD queries, NRZ `EyeGrid` & `Pam4EyeGrid`, `DigitalTrack` bus waveforms, alignment, datasets, and shared-header series |
| `signals` | RF arbitrary-$Z_0$ decibels (`dBm`, `dBV`, `dBµV`, `dBc/Hz`), noise spectral densities (`V/√Hz`, `V²/Hz`), IC semiconductor units (`Ω/□`, `gm/Id`, `fF/µm`, `mS/mm`), and temperature coefficients |
| `simd` | Bulk unit and temperature conversions, scans, typed `axpy_into`, prefix sums, and compensated reductions/norms |
| `tables` | Unit-aware curves (`Linear`, PCHIP, `Makima`, cubic splines, `ChebyshevCurve`) and rectilinear lookup maps with derivatives |
| `uncertainty` | JCGM 100:2008 GUM correlated propagation, Welch–Satterthwaite confidence intervals, second-order curvature, and JCGM 101/102 GUM Supplement 1/2 adaptive & multivariate Monte Carlo (`std`) |
| `full` | Complete companion and interchange suite (`arrays`, `arrow`, `autodiff`, `d-si`, `exact`, `expr`, `geometry`, `interval`, `linalg`, `materials`, `mesh`, `model`, `parquet`, `series`, `signals`, `simd`, `spectral`, `tables`, `uncertainty`) |
| `d-si` | *(opt-in)* PTB/BIPM Digital SI (`D-SI` v2.2) JSON and XML interchange carrying value, unit, and GUM uncertainty (`no_std` + `alloc`) |
| `arrow` | *(opt-in)* Typed Apache Arrow `RecordBatch` export/import with explicit unit metadata and LOD pyramid batches (`std`) |
| `parquet` | *(opt-in)* Typed Apache Parquet dataset read/write with embedded LOD zoom pyramid metadata (`std`) |
| `spectral` | *(opt-in)* Typed FFT, Welch/periodogram PSD and ASD, STFT spectrograms, and IEEE-1241 tone metrics via `furrier` (`std`) |
| `euclid` | *(opt-in)* Typed `euclid` rigid-transform adapter in `thaum::geometry::backends` (`std`) |
| `nalgebra` | *(opt-in)* Typed `nalgebra` rigid-transform adapter in `thaum::geometry::backends` and `num-traits` matrix interop (`std`) |
| `serde` | *(opt-in)* Serialization for quantities, readings, and supported companion types |

## Verification and proof notes

Core invariants are checked by the [compile-fail type-safety matrix](https://github.com/witchcraft-eda/thaum/blob/main/tests/compile_fail/safety_matrix.md), BIPM SI / CODATA 2022 reference suites, JCGM 100:2008 GUM Annex H regression tests, and written technical proof notes:

- [Dimensional and affine soundness](https://github.com/witchcraft-eda/thaum/blob/main/docs/proofs/dimensional_and_affine_soundness.md) — SI dimension algebra, nominal kind separation, and affine torsor laws for temperatures, pressures, and spatial points.
- [Lie-group geometry and automatic differentiation](https://github.com/witchcraft-eda/thaum/blob/main/docs/proofs/lie_group_geometry_and_ad.md) — `SO(3)` / `SE(3)` tangent charts, dual-quaternion seeding, and first-/second-order forward-mode AD exactness.
- [Krawczyk and GUM bounds](https://github.com/witchcraft-eda/thaum/blob/main/docs/proofs/krawczyk_and_gum_bounds.md) — Outward-rounded enclosure contraction, Interval Newton root certification, and GUM first-/second-order uncertainty propagation.
- [Mesh operators, SE(3) kinematics, reverse AD, Taylor models, and GUM supplements](https://github.com/witchcraft-eda/thaum/blob/main/docs/proofs/mesh_operators_and_gum_supplements.md) — Discrete de Rham cochain exactness, `SE(3)` adjoint power invariance and splines, reverse-mode AD adjoint invariance, certified Taylor model containment, and JCGM 101/102 coverage soundness.
- [Axis formatting, 4-tuple LOD pyramids, exact DBU arithmetic, and 3D mask extrusion](https://github.com/witchcraft-eda/thaum/blob/main/docs/proofs/axis_formatting_and_dbu_exactness.md) — Wilkinson/Heckbert SI tick bounds, glitch-exact `(first, min, max, last)` LOD continuity, exact `i64`/`i128` DBU round-trips & predicates, Dompierre conforming prism-to-tetrahedron watertightness ($\chi = 2$), and Kani/`cargo-fuzz` coverage.
- [Pure-Rust CDT/3D meshing, Nédélec/Raviart–Thomas FEM, causal materials, and typed expressions](https://github.com/witchcraft-eda/thaum/blob/main/docs/proofs/cdt_nedelec_fem_and_typed_expr.md) — Exact Shewchuk predicates, Rivara–Plaza LEPP conformity & termination, exact de Rham complex for `H^1`/`H(curl)` (1st & 2nd order)/`H(div)` with Hiptmair–Xu `AMS` & spurious-mode-free Maxwell cavities, Djordjevic–Sarkar Kramers–Kronig passivity, STL quantitative duality, and exact `i128` rational Buckingham $\Pi$ nullspace soundness.

## Development

Run `cargo test --workspace --all-features` from this directory.

See the [example index](https://github.com/witchcraft-eda/thaum/blob/main/examples/README.md)
for runnable models.

## License

The AGPL license is a placeholder, while we won't restrict usage further in the future we're more than willing to make it less restrictive.

## Contributing

Until the license situation is clarified, we don't accept non-trivial patches but feel free to make a pull request and we can have that conversation together and resolve the license in the direction that you would like it to go.
