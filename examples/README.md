# Simulation examples

Run a companion-crate example from the workspace root with
`cargo run -p CRATE --example NAME` (adding `--features ...` when noted). For
example, `cargo run -p thaum-arrays --example runtime_spring_chain` simulates a
runtime-sized chain of masses and springs.

| Crate | Example | Model |
| --- | --- | --- |
| `thaum-arrays` | `runtime_spring_chain` | A chain of masses with a runtime length |
| `thaum-autodiff` | `chemical_reaction`, `spring_equilibrium`, `robot_jacobian`, `radar_tracking`, `wind_tunnel` | Derivatives and sensitivities |
| `thaum-geometry` | `rigid_body_rotation`, `lidar_mapping` | Rigid-body `Body`/`World` dynamics and composed `Lidar -> Robot -> World` transforms |
| `thaum-geometry` | `framed_sensor_jacobian` | AD world velocity of a body-mounted sensor with `--features autodiff` |
| `thaum-series` | `si_quantities_and_wire_serde` | Explicit-unit JSON with `--features serde` |
| `thaum-interval` | `certified_speed`, `interval_enclosure` | Speed bounds and RC time constants |
| `thaum-interval` | `krawczyk_circuit_bounds` | Verified circuit voltages with `--features linalg` |
| `thaum-linalg` | `mna_circuit` | Modified nodal analysis with sparse matrices |

## Examples in `thaum`

Pass the required features shown in the table when running an example through
the root `thaum` facade:

```sh
cargo run -p thaum --features model --example rlc_circuit
cargo run -p thaum --features geometry,autodiff --example framed_sensor_jacobian
cargo run -p thaum --features uncertainty --example gum_annex_h2
cargo run -p thaum --features spectral --example typed_spectrum
```

| Example | Model | Required Feature |
| --- | --- | --- |
| `heated_tank` | Heated tank | — |
| `heat_diffusion` | Thermal diffusion | — |
| `rlc_circuit` | RLC circuit | `model` |
| `ac_rlc_circuit` | AC circuit with complex quantities | `linear` |
| `coupled_springs` | Fixed-size coupled springs | `linear` |
| `driven_pendulum` | Driven pendulum | `model` |
| `projectile_in_wind` | Projectile with wind | `linear` |
| `satellite_orbit` | Orbital motion | `linear` |
| `framed_sensor_jacobian` | Direct Lie-group `SO(3)`/`SE(3)` AD Jacobian for a framed 3D sensor pose | `geometry,autodiff` |
| `gum_annex_h2` | NIST/JCGM 100:2008 GUM Annex H.2 correlated impedance uncertainty propagation | `uncertainty` |
| `typed_spectrum` | Typed FFT, Welch PSD/ASD, IEEE-1241 tone metrics, and Parseval check | `spectral` |

## Runtime spring chain

```sh
cargo run -p thaum-arrays --example runtime_spring_chain -- 32 4000 0.5ms
```

The arguments select the number of masses, number of integration steps, and a
unit-aware time step. Defaults are 32 masses, 4,000 steps, and 0.5 ms. Node counts
must be positive; time steps must be positive and at most 10 ms. Invalid counts,
quantity kinds, or steps return an error before simulation storage is allocated.

Each mass is 0.5 kg. Springs have stiffness 20 N/m, the walls at both ends are
fixed, and each mass has damping 0.2 N·s/m. The center mass starts displaced by
2 cm. Semi-implicit Euler uses the current elastic and damping forces to update
velocity, then updates displacement with that velocity.

[`runtime_spring_chain.rs`](https://github.com/witchcraft-eda/thaum/blob/main/crates/thaum-arrays/examples/runtime_spring_chain.rs) demonstrates:

- Runtime matrix/vector construction and checked configuration.
- Flat stiffness construction through `from_fn()`.
- Repeated `apply_into()` with a prepared force buffer.
- Disjoint vector splits to update halves of the state without copying.
- Zipped component iteration for state updates and energy calculations.
- Typed energy calculation and a final report in centimeters and joules.

All state and force buffers are prepared before the time loop. The dense
stiffness matrix uses quadratic storage; the example focuses on runtime shapes
and borrowing. It does not require optional features. Its tests exercise one,
two, and larger node counts, damping, finite states, and invalid configuration:

```sh
cargo test -p thaum-arrays --example runtime_spring_chain
```

## Conversions and matrix products

- In `thaum-series`, scan a `PrefixedSeries` with `iter_si()` or `iter_quantities()`. Both reuse the
  header conversion. Use `copy_si_into` to fill an existing buffer.
  `try_from_si_slice`, `try_from_quantities` and `UnitSeries::try_from_prefixed`
  reject non-finite readings at construction. The infallible constructors retain
  them for in-memory processing and serialization rejects them.
- Use `UnitSeries::from_si_auto("V", &[0.001])` for SI input and
  `UnitSeries::new("m", "V", vec![1.0])` for readings in millivolts.
  `values()` returns the stored readings. `to_si_vec()` converts percent and ppm
  to fractions, `%/V` to fractions per volt, and `ppm/degC` to fractions per kelvin.
  `to_celsius_vec()` converts absolute temperature points. For a `delta_K`
  temperature difference, `to_si_vec()` gives the same numeric change in °C.
- With the `thaum-arrays/linalg` feature, call `left.matmul_scratch_req(right, exec)` to
  size a reusable buffer for `left.matmul_into_with_scratch(right, out, exec, stack)`.
  This lets large or strided products use the full kernel workspace.
