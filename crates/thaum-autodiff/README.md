# thaum-autodiff

Differentiate physical models with typed inputs, outputs, and rates.
Add `thaum` and `thaum-autodiff` to your dependencies. The latter enables
the `autodiff` feature of `thaum` automatically. Import `Dual` and the
derivative helpers from `thaum_autodiff`. The core feature supplies the
arithmetic and works on its own for hand-written tangent calculations.

```rust
use thaum::f64::*;
use thaum_autodiff::{DifferentiationError, directional_derivative};

fn main() -> Result<(), DifferentiationError> {
    let side = 3.0 * meter;
    let change = 2.0 * meter;
    let area_change = directional_derivative(|s| s * s, side, change)?;
    assert_eq!(area_change, 12.0 * meter * meter);
    Ok(())
}
```

`directional_derivative` computes the first-order change in a single model
evaluation. For a square of side `s`, this gives `2 s Δs`. Use `time_derivative`
with a speed to obtain an area per unit time.

Use `linearize` for a reusable Jacobian, `linearize_state` for states with
distinct increments, or `finite_difference` for an opaque model that accepts
only ordinary values. Each has a `try_` variant that preserves model errors.
