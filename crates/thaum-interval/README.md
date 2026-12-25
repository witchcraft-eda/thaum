# thaum-interval

Compute outward-rounded bounds with typed units. Parse decimal endpoints
directly to preserve the input precision before rounding outward.

```rust
use thaum::f64::*;
use thaum_interval::{BoundsCheck, Enclosure, EnclosureError};

fn main() -> Result<(), EnclosureError> {
    let distance = Enclosure::<Length>::parse_bounds("1.99 cm", "2.01 cm")?;
    let time = Enclosure::<Time>::parse_bounds("0.9 s", "1.1 s")?;
    let speed = distance.checked_div(time)?;
    assert_eq!(speed.check_bounds("0 m/s", "0.03 m/s")?, BoundsCheck::Within);

    let readings = speed.in_unit(meter / second)?;
    let (lo, hi) = readings.decimal_bounds(8).ok_or(EnclosureError::Empty)?;
    println!("Speed in [{lo}, {hi}] m/s");
    Ok(())
}
```

Use `check_bounds` for inclusive decimal limits. Only `Within` certifies
compliance. `Outside` means all possible values fall outside the limits.
`Inconclusive` means a limit crosses the enclosure or rounding leaves too
little information to decide. Empty enclosures and reversed limits return errors.

`is_subset_of` compares the stored sets. Parsing a limit such as `0.11 m`
rounds it outward, so even `0.1100000000000000001 m` can appear to fit.
`check_bounds` reports `Inconclusive` in that case.

Use `in_unit` followed by `decimal_bounds(places)` to print a certified range.
This rounds the lower endpoint down and the upper endpoint up. Printing the
floats from `bounds()` directly can round inward. For example, `decimal_bounds(17)`
prints the lower bound for `1/15` in `f64` as `0.06666666666666666`. Default float
formatting gives `0.06666666666666667`, which exceeds the exact quotient.
`Enclosure::to_string()` preserves the endpoint bits for lossless round trips.

Run `cargo run -p thaum-interval --example certified_speed` for both
precisions. Enable `serde` for serialization or `linalg` for verified
linear systems. Try `cargo run -p thaum-interval --features linalg --example krawczyk_circuit_bounds`.
