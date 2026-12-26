# Thaum

Thaum is a typed physical quantities and dimensional analysis library for Rust.

Values are stored in canonical SI units in `f64` or `f32` with compile-time dimensional checking, distinct nominal kinds (`Energy` vs. `Torque`, `Frequency` vs. `Activity`, `AbsorbedDose` vs. `EquivalentDose`), and affine torsors for absolute temperatures, pressures, and framed spatial points. The core crate supports `#![no_std]` (with optional `alloc`) and is verified against BIPM SI (2019) / NIST CODATA 2022 constants, JCGM 100:2008 (GUM) Annex H uncertainty propagation benchmarks, a compile-fail type-safety matrix, and written technical proof notes.

```toml
[dependencies]
thaum = "0.1"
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

Only `std` is enabled by default to keep the dependency footprint small. Disable default features for `#![no_std]` support (adding `alloc` when needed), enable `full` for the core companion suite, or pick individual modules. Optional external-ecosystem bridges (`spectral` via `furrier`, `euclid`, `nalgebra`, and `serde`) are opt-in and not enabled by `full`.

| Feature | What it provides |
| :--- | :--- |
| `std` | *(default)* Core quantities, parsing, readings, grids, and CODATA 2022 constants |
| `alloc` | Allocation-backed parsing, catalogs, and formatting without `std` |
| `exact` | Exact rational/decimal/π unit-scale metadata for deferred rounding |
| `num-traits` | `num-traits` implementations on core quantities |
| `linear` | Complex quantities, frames, fixed-size vectors, matrices, and small solves |
| `model` | `QuantitySpace`, `StateSpace`, `LinearMap`, and their derive/declarative macros |
| `arrays` | Runtime vectors, matrices, and strided views |
| `autodiff` | First- and second-order forward-mode AD (`Dual`, `Jet`, `HyperDual`, Jacobians, Hessians, Lie-group `SO(3)`/`SE(3)` seeding) and finite differences |
| `geometry` | Frame-checked 2D/3D points, active rotations (`SO(2)`/`SO(3)`), and rigid transforms (`SE(2)`/`SE(3)`) |
| `interval` | Outward-rounded enclosures, certified 1D Interval Newton root isolation, interval batch arithmetic, and Krawczyk linear bounds (with `linalg-dense`) |
| `linalg-dense` | Typed dense LU, QR, SVD, least-squares solvers, and residual reports (`std`) |
| `linalg-sparse` | Typed sparse and iterative linear solvers, partitioned operators, and residual reports (`std`) |
| `linalg` | Both `linalg-dense` and `linalg-sparse` |
| `series` | Typed waveforms (`Trace`), min/max LOD decimation, alignment, datasets, and shared-header series |
| `signals` | Decibels, noise spectral densities (`V/√Hz`, `V²/Hz`), and temperature coefficients |
| `simd` | Bulk unit and temperature conversions, scans, typed `axpy_into`, prefix sums, and compensated reductions/norms |
| `tables` | Unit-aware curves (`Linear`, PCHIP, `Makima`, cubic splines, `ChebyshevCurve`) and rectilinear lookup maps with derivatives |
| `uncertainty` | JCGM 100:2008 GUM correlated uncertainty propagation, Welch–Satterthwaite confidence intervals, second-order curvature propagation, and variance budgets (`std`) |
| `full` | Core companion suite (`arrays`, `autodiff`, `geometry`, `interval`, `linalg`, `model`, `series`, `signals`, `simd`, `tables`, `uncertainty`) |
| `spectral` | *(opt-in)* Typed FFT, Welch/periodogram PSD and ASD, STFT spectrograms, and IEEE-1241 tone metrics via `furrier` (`std`) |
| `euclid` | *(opt-in)* Typed `euclid` rigid-transform adapter in `thaum::geometry::backends` (`std`) |
| `nalgebra` | *(opt-in)* Typed `nalgebra` rigid-transform adapter in `thaum::geometry::backends` and `num-traits` matrix interop (`std`) |
| `serde` | *(opt-in)* Serialization for quantities, readings, and supported companion types |

## Verification and proof notes

Core invariants are checked by the [compile-fail type-safety matrix](https://github.com/witchcraft-eda/thaum/blob/main/tests/compile_fail/safety_matrix.md), BIPM SI / CODATA 2022 reference suites, JCGM 100:2008 GUM Annex H regression tests, and written technical proof notes:

- [Dimensional and affine soundness](https://github.com/witchcraft-eda/thaum/blob/main/docs/proofs/dimensional_and_affine_soundness.md) — SI dimension algebra, nominal kind separation, and affine torsor laws for temperatures, pressures, and spatial points.
- [Lie-group geometry and automatic differentiation](https://github.com/witchcraft-eda/thaum/blob/main/docs/proofs/lie_group_geometry_and_ad.md) — `SO(3)` / `SE(3)` tangent charts, dual-quaternion seeding, and first-/second-order forward-mode AD exactness.
- [Krawczyk and GUM bounds](https://github.com/witchcraft-eda/thaum/blob/main/docs/proofs/krawczyk_and_gum_bounds.md) — Outward-rounded enclosure contraction, Interval Newton root certification, and GUM first-/second-order uncertainty propagation.

## Development

Run `cargo test --workspace --all-features` from this directory.

See the [example index](https://github.com/witchcraft-eda/thaum/blob/main/examples/README.md)
for runnable models.

## License

The AGPL license is a placeholder, while we won't restrict usage further in the future we're more than willing to make it less restrictive.

## Contributing

Until the license situation is clarified, we don't accept non-trivial patches but feel free to make a pull request and we can have that conversation together and resolve the license in the direction that you would like it to go.
