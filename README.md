# Thaum #

Thaum is a typed physical quantities and dimensional analysis library for Rust.

This is a preview and mostly vibe-coded so don't expect this to be the numerically stable thing known to man, once the API is locked down though the plan is to validate and work through the proofs.

```toml
[dependencies]
thaum = { git = "https://github.com/witchcraft-eda/thaum.git" }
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

Only `std` is enabled by default, add `features = ["full"]` for all modules or pick them up individually. Disable default features for `#![no_std]` support (with optional `alloc`).

| Feature       | What it provides                                                    |
|:------------- |:------------------------------------------------------------------- |
| std           | Core quantities, parsing, readings, grids, and CODATA 2022 constants |
| alloc         | Allocation-backed parsing, catalogs, and formatting without `std`   |
| linear        | Complex quantities, frames, fixed-size vectors, matrices, and solves |
| model         | `QuantitySpace`, `StateSpace`, `LinearMap`, and their macros        |
| arrays        | Runtime vectors, matrices, and strided views                        |
| autodiff      | Forward-mode differentiation, Jacobians, and finite differences     |
| interval      | Outward-rounded enclosures and certified linear bounds              |
| linalg-dense  | Typed dense linear solvers and residual reports                     |
| linalg-sparse | Typed sparse and iterative linear solvers and residual reports      |
| linalg        | Both `linalg-dense` and `linalg-sparse`                             |
| series        | Waveforms, traces, and datasets with shared unit headers            |
| signals       | Decibels, noise densities, and temperature coefficients             |
| simd          | Bulk conversions, scans, and compensated reductions                 |
| tables        | Unit-aware curves and rectilinear lookup maps with derivatives      |
| uncertainty   | NIST GUM correlated uncertainty propagation and variance budgets    |

Enable `serde` separately to serialize quantities, readings, and supported companion types.

## Development ##

For a local checkout, put [Broomstick](https://github.com/witchcraft-eda/broomstick)
and [Gemmstone](https://github.com/witchcraft-eda/gemmstone) beside `thaum`.

Run `cargo test --workspace --all-features` from this directory.

See the [example index](https://github.com/witchcraft-eda/thaum/blob/main/examples/README.md)
for runnable models.

## License ##

The AGPL license is a placeholder, while we won't restrict usage further in the future we're more than willing to make it less restrictive.

## Contributing ##

Until the license situation is clarified, we don't accept non-trivial patches but feel free to make a pull request and we can have that conversation together and resolve the license in the direction that you would like it to go.
