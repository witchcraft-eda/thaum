# thaum-simd

Convert a slice of quantities into a caller-provided buffer. Bulk operations
use four-lane NEON kernels on AArch64 and portable Rust on other targets.

```rust
use thaum::f64::*;
use thaum_simd::{min_max, to_unit_slice};

fn main() -> Result<(), thaum::ShapeError> {
    let lengths = [2.0 * meter, 0.5 * meter];
    let mut readings = [0.0; 2];
    to_unit_slice(&lengths, centimeter, &mut readings)?;
    assert_eq!(readings, [200.0, 50.0]);
    assert_eq!(min_max(&readings), Some((50.0, 200.0)));
    Ok(())
}
```

Use `sum_blocked_neumaier` for compensated sums. The default `dot` feature
adds `dot_blocked_neumaier` and the linear quantity traits. For temperature
points, use `temperatures_to_unit_slice` or
`temperatures_from_unit_slice` to account for the offset.
