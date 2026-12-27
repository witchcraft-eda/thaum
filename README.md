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

Core invariants are checked by the [compile-fail type-safety matrix](https://github.com/witchcraft-eda/thaum/blob/main/tests/compile_fail/safety_matrix.md), BIPM SI / CODATA 2022 reference suites, JCGM 100:2008 GUM Annex H regression tests, `cargo kani` bounded model checking, `cargo-fuzz` parser fuzzing, and written technical proof notes:

- [Dimensional and affine soundness](https://github.com/witchcraft-eda/thaum/blob/main/docs/proofs/dimensional_and_affine_soundness.md) — SI dimension algebra, nominal kind separation, and affine torsor laws for temperatures, pressures, and spatial points.
- [Lie-group geometry and automatic differentiation](https://github.com/witchcraft-eda/thaum/blob/main/docs/proofs/lie_group_geometry_and_ad.md) — `SO(3)` / `SE(3)` tangent charts, dual-quaternion seeding, and first-/second-order forward-mode AD exactness.
- [Krawczyk and GUM bounds](https://github.com/witchcraft-eda/thaum/blob/main/docs/proofs/krawczyk_and_gum_bounds.md) — Outward-rounded enclosure contraction, Interval Newton root certification, and GUM first-/second-order uncertainty propagation.
- [Mesh operators, SE(3) kinematics, reverse AD, Taylor models, and GUM supplements](https://github.com/witchcraft-eda/thaum/blob/main/docs/proofs/mesh_operators_and_gum_supplements.md) — Discrete de Rham cochain exactness, `SE(3)` adjoint power invariance and splines, reverse-mode AD adjoint invariance, certified Taylor model containment, and JCGM 101/102 coverage soundness.
- [Axis formatting, 4-tuple LOD pyramids, exact DBU arithmetic, and 3D mask extrusion](https://github.com/witchcraft-eda/thaum/blob/main/docs/proofs/axis_formatting_and_dbu_exactness.md) — Wilkinson/Heckbert SI tick bounds, glitch-exact `(first, min, max, last)` LOD continuity, exact `i64`/`i128` DBU round-trips & predicates, Dompierre conforming prism-to-tetrahedron watertightness ($\chi = 2$), and Kani/`cargo-fuzz` coverage.
- [Pure-Rust CDT/3D meshing, Nédélec/Raviart–Thomas FEM, causal materials, and typed expressions](https://github.com/witchcraft-eda/thaum/blob/main/docs/proofs/cdt_nedelec_fem_and_typed_expr.md) — Exact Shewchuk predicates, Rivara–Plaza LEPP conformity & termination, exact de Rham complex for `H^1`/`H(curl)` (1st & 2nd order)/`H(div)` with Hiptmair–Xu `AMS` & spurious-mode-free Maxwell cavities, Djordjevic–Sarkar Kramers–Kronig passivity, STL quantitative duality, and exact `i128` rational Buckingham $\Pi$ nullspace soundness.

### Performance and verification scorecard (AMD Zen 5)

Measured on an AMD Ryzen 7 9800X3D (Zen 5, native 512-bit `AVX-512F`/`DQ`/`VL`/`BW` + `AVX2` + `FMA`, 96 MiB 3D V-Cache, Linux x86_64 default release build using runtime `AVX-512` dispatch, exact bit/`NaN`/signed-zero parity with scalar):

- **Zero-cost assembly audit (`-C target-cpu=native`)**: 18 / 18 typed `Quantity<T>`, `Temperature`, and `Reading` arithmetic & unit-conversion loops emit **0 extra instructions** and **0 cross-crate calls** compared with raw `f64` loops across `opt-level=s`, `2`, and `3` (including `Reading<Temperature, Celsius>::in_unit(fahrenheit)` auto-vectorizing to 512-bit `zmm` registers).
- **Zero warm-loop heap allocations**: Verified via thread-local and global counting allocator ([tests/unit_allocations.rs](https://github.com/witchcraft-eda/thaum/blob/main/tests/unit_allocations.rs)) with **`0` allocations** post-init across `thaum-core` typed arithmetic/conversion loops, ASCII & Unicode `SpiceDialect` and `UCUM` quantity parsing, `thaum-simd` (`f64`, `f32`, and `thaum_simd::lex`), `Trace::decimate_minmax_lod_into`, `WaveformPyramid::{query_viewport_into, decimate_level_into}`, and companion crates (both Linux x86_64 and Windows MSVC).
- **Formal verification (`cargo kani -p thaum-core --all-features`)**: Kani `0.69.0` / CBMC `6.11.0` — **5 / 5 harnesses verified** (1,538 / 1,538 checks, **0 counterexamples**): `dyn_quantity_dimension_safety`, `absolute_pressure_non_negative_invariant`, `temperature_affine_torsor_invariants`, `si_prefix_exact_power_of_ten_invariants`, and `dimension_abelian_group_laws`.
- **Parser fuzzing (`cargo +nightly fuzz`, libFuzzer + ASan, 60 s per target)**: **5,489,265** total executions, **0 crashes / 0 panics** across `fuzz_spice` (873,550 runs), `fuzz_ucum` (2,207,983 runs), and `fuzz_dsi` (2,407,732 runs).

| Kernel / Workload (Zen 5, runtime `AVX-512F`/`DQ`/`VL`/`BW`) | Baseline | Optimized | Speedup |
| :--- | ---: | ---: | ---: |
| `thaum_simd::all_finite` (`f64`, 512 KiB, `vfpclasspd`) | 196.97 GB/s | **248.68 GB/s** | 1.26× |
| `thaum_simd::min_max` (`f64`, 512 KiB) | 13.96 GB/s | **268.38 GB/s** | 19.2× |
| `thaum_simd::max_abs` (`f64`, 512 KiB) | 14.11 GB/s | **275.95 GB/s** | 19.6× |
| `thaum_simd::sum_abs` (`f64`, 512 KiB) | 7.85 GB/s | **129.56 GB/s** | 16.5× |
| `thaum_simd::norm_l2` (`f64`, 512 KiB) | 5.86 GB/s | **106.99 GB/s** | 18.3× |
| `thaum_simd::min_max` (`f32`, 512 KiB) | 6.98 GB/s | **270.94 GB/s** | 38.8× |
| `thaum_simd::max_abs` (`f32`, 512 KiB) | 7.06 GB/s | **275.12 GB/s** | 39.0× |
| `thaum_simd::sum_abs` (`f32`, 512 KiB) | 4.52 GB/s | **129.35 GB/s** | 28.6× |
| `thaum_simd::norm_l2` (`f32`, 512 KiB, blocked-Neumaier FMA) | 43.82 GB/s | **143.94 GB/s** | 3.28× |
| `thaum_simd::add_slice` / `sub_slice` (`f64`, 128 MiB/arr, `vmovntpd`) | 36.47 / 37.06 GB/s | **51.02 / 50.82 GB/s** | 1.40× / 1.37× |
| `thaum_simd::axpy_into` / `clamp_into` (`f64`, 128 MiB/arr, `vmovntpd`) | 37.89 / 37.40 GB/s | **51.93 / 42.94 GB/s** | 1.37× / 1.15× |
| `thaum_simd::add_slice` / `axpy_into` (`f32`, 128 MiB/arr, `vmovntps`) | 36.11 / 37.13 GB/s | **49.95 / 51.56 GB/s** | 1.38× / 1.39× |
| `thaum_simd::norm_l2` (`f32`, 128 MiB/arr DRAM) | 39.47 GB/s | **61.03 GB/s** | 1.55× |
| Odd tails `min_max` / `sum_abs` / `norm_l2` (`f64`, `N = 13`, `avx512vl`) | 13.3 / 31.6 / 37.2 ns | **5.9 / 4.5 / 6.1 ns** | 2.3× / 7.0× / 6.1× |
| Odd tails `min_max` / `sum_abs` / `norm_l2` (`f32`, `N = 13`, `avx512vl`) | 32.8 / 58.0 / 37.9 ns | **5.9 / 4.7 / 6.3 ns** | 5.6× / 12.3× / 6.0× |
| `thaum_simd::lex::{is_ascii, skip_ascii_whitespace, find_byte}` (512 KiB, `AVX-512BW`) | — | **191.8 / 178.8 / 187.6 GB/s** | — |
| `thaum_simd::lex::{scan_ascii_digits, split_whitespace_ranges}` (512 KiB, `AVX-512BW`) | — | **181.0 / 5.80 GB/s** | — |
| `SpiceDialect::parse_scalar_with_tail` (ASCII / Unicode) | 20.8 / 66.7 ns | **12.1 / 16.7 ns** (500 / 360 MB/s) | 1.71× / 4.00× |
| `SpiceDialect::parse_leading_with_tail` | 158.8 ns (84 MB/s) | **14.6 ns** (916 MB/s) | 10.9× |
| `UCUM::{parse_ucum_unit, parse_ucum_dyn, parse_ucum_quantity}` | 148.1 / 127.3 / 94.1 ns | **78.5 / 58.0 / 43.1 ns** | 1.89× / 2.19× / 2.18× |
| `D-SI::parse_dsi_unit` | 377.0 ns (43 MB/s) | **133.6 ns** (121 MB/s) | 2.82× |
| `D-SI::from_dsi_xml` (single `si:real` / 100-item `si:realList`) | 1774.7 / 1365.2 ns | **544.6 / 419.2 ns** (872 / 632 MB/s) | 3.26× / 3.26× |
| `D-SI::from_dsi_json` (single `si:real` / 100-item `si:realList`) | 1084.7 / 960.0 ns | **462.9 / 375.5 ns** (925 / 429 MB/s) | 2.34× / 2.56× |
| `Trace::decimate_minmax_lod_into` (`N = 1M` / `N = 8M`) | 12.77 GB/s | **58.47 / 56.39 GB/s** | 4.6× |
| `WaveformPyramid::from_shared` (`f = 8`, `N = 1M`, fused `vfpclasspd`) | 8.02 GB/s | **10.98 GB/s** | 1.37× |
| `WaveformPyramid::query_viewport_into` (full `N = 8M`, `f = 8`) | 703.89 GB/s | **792.46 GB/s** | 1.13× |

## Development

Run `cargo test --workspace --all-features` from this directory.

See the [example index](https://github.com/witchcraft-eda/thaum/blob/main/examples/README.md)
for runnable models.

## License

The AGPL license is a placeholder, while we won't restrict usage further in the future we're more than willing to make it less restrictive.

## Contributing

Until the license situation is clarified, we don't accept non-trivial patches but feel free to make a pull request and we can have that conversation together and resolve the license in the direction that you would like it to go.
