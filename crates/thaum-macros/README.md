# thaum-macros

This crate implements the procedural macros re-exported by `thaum`.
Enable `features = ["model"]` on your `thaum` dependency and import the macros from there.

## A state and its rate

`QuantitySpace` gives a struct field selectors and arithmetic. Add
`#[quantity_space(rate = MotionRate)]` to generate a matching rate type.
Multiplying a rate by elapsed time produces a change in the state.

```rust
use thaum::f64::*;
use thaum::{QuantitySpace, linear_map};

#[derive(Clone, Copy, QuantitySpace)]
#[quantity_space(rate = MotionRate)]
struct Motion {
    position: Length,
    speed: Velocity,
}

fn main() {
    let coast = linear_map!(|s: Motion| MotionRate { position: s.speed });
    let start = Motion {
        position: 2.0 * meter,
        speed: 3.0 * meter / second,
    };
    let end = start + (coast * start) * (4.0 * second);
    assert_eq!(end.position, 14.0 * meter);
    assert_eq!(end.speed, start.speed);
}
```

Omit a row to make it zero. Here the speed stays constant. You can also specify
the coefficients directly with
`linear_map! { Motion => MotionRate { position: { speed: 1.0 } } }`.

- Apply `#[cfg]` to the whole `linear_map!` invocation. Conditional rows
  and empty coefficient lists are rejected.
- Use named linear fields with one precision. For a temperature change,
  use `TemperatureDifference`.
- Add constant forcing after applying a linear map. A product of two input
  fields or division by an input field makes the equation nonlinear.
- If Cargo calls the dependency `measure`, import from `measure` and use
  `#[quantity_space(crate = measure, rate = MotionRate)]`.
- Use `quantity_space!` for a record shared by ordinary and differentiable
  quantity families. Field docs carry over to the generated records. Apply
  `#[cfg(...)]` to the whole invocation so all records have the same fields.
  The `thaum::family` docs cover that form.

For a record containing points such as `Temperature` or `AbsolutePressure`,
derive `thaum::StateSpace` along with `Clone, Copy`. A `Cylinder` with a
`pressure: AbsolutePressure` field gets a `CylinderIncrement` containing
`PressureDifference` and a `CylinderRate` containing `PressureRate`. Use
`#[state_space(increment = Change, rate = Rate)]` to choose the names.

Mark each `FrameRotation` or `RigidTransform3` field with `#[state_space(body)]`
for rates in the source frame or `#[state_space(world)]` for the destination
frame. Use `#[state_space(local)]` for a nested record that already selects
its own frames.
