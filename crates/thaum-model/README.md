# thaum-model

Use `QuantitySpace` to describe a fixed set of coordinates and `LinearMap` to
apply, compose or solve maps between such spaces. This crate has no dependency
on a particular unit catalog. Use the `model` feature of `thaum` to derive
named records and to select SI time derivatives automatically.

`into_coordinates` preserves declaration order in a fixed-size array.
For external slices, `SpaceValue::try_read_coordinates` and
`try_write_coordinates` check the component count before copying.

```rust
use thaum_model::LinearMap;

fn main() {
    let gain = LinearMap::<f64, f64>::from_si_rows([[2.0]]);
    assert_eq!(gain * 3.0, 6.0);
    assert_eq!(gain.solve(6.0).unwrap(), 3.0);
}
```
