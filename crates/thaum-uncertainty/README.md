# thaum-uncertainty

Propagate standard uncertainties through a formula. Register each measurement
once. Reusing the same source preserves correlation, so a shared offset
cancels when taking a difference.

```rust
use thaum::f64::*;
use thaum_uncertainty::UncertaintyModel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut model = UncertaintyModel::new();
    let offset = model.independent("offset", 2.0 * millivolt, 0.1 * millivolt)?;
    let difference = offset.clone() - offset;
    assert_eq!(difference.try_standard_uncertainty(&model)?, 0.0 * volt);
    Ok(())
}
```

`bind_source` checks the physical kind registered with the source. Use
`bind_source_si` only when supplying a raw SI sensitivity. Checked queries
such as `try_correlation` report unknown sources and undefined results.

Use `variance_budget(&model)` to identify the largest contributors to
first-order variance. For guaranteed bounds, use `thaum-interval`.
