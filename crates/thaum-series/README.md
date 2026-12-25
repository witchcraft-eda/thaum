# thaum-series

Store a waveform or a table with one unit header shared by all the samples.
Use [`PrefixedSeries`] when the quantity type is known at compile time.
Use [`UnitSeries`] for runtime unit labels such as `dBm`, `degC` or `V/rtHz`.

```rust
use thaum::f64::millivolt;
use thaum_series::{PrefixedSeries, UnitSeries};

fn main() -> Result<(), thaum::ParseQuantityError> {
    let samples = [millivolt.reading(125.0), millivolt.reading(375.0)];
    let trace = PrefixedSeries::from_readings(&samples)?;
    assert!(trace.iter_readings(millivolt).eq(samples));
    assert_eq!(trace.values(), &[125.0, 375.0]);
    assert_eq!(trace.mean(), Some(250.0 * millivolt));
    assert_eq!(trace.to_quantities()[0], 125.0 * millivolt);

    let levels = UnitSeries::new("", "dBm", vec![-10.0, -6.0])?;
    assert_eq!(levels.unit_label(), "dBm");
    Ok(())
}
```

For a CSV column, parse the label once with `SeriesUnit::parse("mV")`, then
call `header.series(samples)` for each batch. `UnitSeries::from_label_auto`
selects a prefix when the input uses a coherent base unit.

Use `values()` for stored numbers. `UnitSeries::to_si_vec` returns a result.
It converts dBm to watts and dBV to volts. Relative levels and device counts
need a reference. Use `plot_values()` to keep levels in display coordinates.
Both series types validate the header once. `iter_readings(unit)` on a typed
series converts lazily without allocating a second array. Use `try_iter_readings`
or `try_readings` to catch overflow and underflow at the destination precision.
`try_convert_into(unit, &mut output)` checks the whole batch before writing.

Use `rms()` for linear quantities. With `f64` samples, `power.integrate(&time)`
applies the trapezoidal rule in sample order and returns typed energy. A
mismatched time axis returns `SeriesError::LengthMismatch`.

## Typed traces

`Trace::new(times, voltages)?` pairs two owned vectors. Use
`Trace::from_slices(&times, &voltages)?` for borrowed samples. Both check
equal lengths, finite values and at least two strictly increasing coordinates.
`trace.interpolate(2.5 * millisecond)?` returns a voltage and rejects queries
outside the trace. Enable `tables` to copy samples into a `thaum_tables::Curve`
with a chosen interpolation and boundary policy.

Use `voltage.try_mul(&current)?.integrate()?` for energy. Arithmetic checks
every coordinate. Resample explicitly with `current.resample(voltage.axis())?`
when the two traces have different knots. `derivative()` uses the axis step to
determine the resulting unit. `cumulative_integral()` starts at zero.
Derivatives and integrals of readings return canonical quantities. A rise
of 1 m over 1,000 mm gives a dimensionless slope of 1. Differentiating a
temperature or pressure trace over time returns `TemperatureRate` (K/s) or
`PressureRate` (Pa/s). Integrating either rate gives a difference.
For unnamed quotients, `trace.slopes()?` gives one slope per knot.
Use `slope.apply(dx)` to obtain the output change for a physical input step.

`Trace` accepts temperatures, absolute and gauge pressures, and native
`Reading` values on either axis. `UnitSeries::from_samples` and `to_samples`
share the same conversions. On the wire, `K` and `mdegC` denote points.
Write `delta_K` or `delta_mdegC` for changes in temperature.
Pressure columns must specify a reference, such
as `bar(a)` or `bar(g)`. For local symbols use `SeriesUnit::parse_with_catalog`
or `PrefixedSeries::from_catalog` for compound units.

## Serde

Enable the `serde` feature to serialize either series as a single object.
The `#[serde(with = "thaum_series::serde_series")]` adapter uses the same
representation for `Vec<Q>` fields.

```json
{ "kind": "voltage", "prefix": "m", "unit": "V", "values": [125.0, 375.0] }
```

Deserialization rejects bare arrays, unknown fields, non-finite readings,
invalid units and incompatible dimensions for typed series.

Typed columns carry one stable `kind` per column, shared across precisions.
This distinguishes specific enthalpy from specific internal energy even when
both use `J/kg`. For untagged imports, specify the target type with `to_samples`
or attach the source schema with `with_kind` before forwarding the column.
