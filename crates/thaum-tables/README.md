# thaum-tables

Use a typed calibration curve when the input and output have different units.
Values are stored in the supplied types. Sampling and gradient evaluation use
double precision and allocate no memory after construction.

Axes and values accept quantities or `Reading` samples in either precision.
Interpolation preserves the supplied scales. Slopes and gradients use
physical differences, so `slope.apply(1.0 * second)` returns a temperature
change even for a curve of Celsius readings against millisecond readings.
Use `slope.try_quantity()?` to get a named rate such as `TemperatureRate`.

```rust
use thaum::f64::*;
use thaum_tables::{Axis, Boundary, Curve, Interpolation};

fn main() -> Result<(), thaum_tables::Error> {
    let curve = Curve::new(
        Axis::new(vec![1000.0 * rpm, 3000.0 * rpm], Boundary::Clamp),
        vec![120.0 * newton_meter, 180.0 * newton_meter],
        Interpolation::Linear,
    )?;
    let (torque, slope) = curve.sample_with_slope(2000.0 * rpm)?;
    assert!((torque.in_unit(newton_meter) - 150.0).abs() < 1e-10);
    let change: Torque = slope.apply(100.0 * rpm);
    assert!((change.in_unit(newton_meter) - 3.0).abs() < 1e-10);
    Ok(())
}
```

- `Axis::new` stores the knots. Building a `Curve`, `Table2` or `Table3`
  validates them and checks the sample shape.
- Choose linear or shape-preserving cubic Hermite interpolation for a curve.
  Cubic extrapolation extends the endpoint tangent linearly.
- Use `Table2` and `Table3` for bilinear and trilinear interpolation. The last
  axis varies fastest. Each axis independently rejects, clamps, extrapolates
  or wraps. Periodic axes include both endpoints and require equal samples.
- A clamped coordinate outside the domain has zero derivative. An interior
  knot uses the right derivative. Temperature tangents are differences.
- Use `sample_with_slope_and_cursor` on curves or `sample_with_gradient_and_cursor`
  on grids to reuse the previous cell. With
  `autodiff`, `sample_dual` propagates a directional perturbation.
- With `serde`, serialize and deserialize `Curve`, `Table2` and `Table3`
  directly. Loading validates the knots, shape, seams and finite values,
  then rebuilds the interpolation coefficients.
