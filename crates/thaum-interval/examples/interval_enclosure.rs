//! Certified interval arithmetic enclosures for toleranced RC filter time constants
//! and worst-case current bounds.
//!
//! Run with:
//! ```sh
//! cargo run -p thaum-interval --example interval_enclosure
//! ```

use thaum::f64::*;
use thaum_interval::{BoundsCheck, Enclosure, EnclosureError};

fn main() -> Result<(), EnclosureError> {
    // 10 kOhm (+/- 1%) resistor and 4.7 pF (+/- 5%) capacitor
    let r = Enclosure::<Resistance>::parse_bounds("9.9 kOhm", "10.1 kOhm")?;
    let c = Enclosure::<Capacitance>::parse_bounds("4.465 pF", "4.935 pF")?;
    let v_dd = Enclosure::<Voltage>::parse_bounds("1.75 V", "1.85 V")?;

    // Outward-rounded bounds for tau = R * C and DC current I = V_dd / R
    let tau = r * c;
    let i_dc = v_dd.checked_div(r)?;

    assert_eq!(tau.check_bounds("40 ns", "55 ns")?, BoundsCheck::Within);

    for (name, readings, symbol) in [
        ("R", r.in_unit(kiloohm)?, "kOhm"),
        ("C", c.in_unit(picofarad)?, "pF"),
        ("tau", tau.in_unit(nanosecond)?, "ns"),
        ("Idc", i_dc.in_unit(microampere)?, "µA"),
    ] {
        let (lo, hi) = readings.decimal_bounds(6).ok_or(EnclosureError::Empty)?;
        println!("{name:3} = [{lo}, {hi}] {symbol}");
    }
    Ok(())
}
