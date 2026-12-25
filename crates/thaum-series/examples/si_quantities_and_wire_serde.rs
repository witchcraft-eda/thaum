//! Typed SI quantities (`Voltage`, `Capacitance`, `Temperature` in Celsius) and strict
//! unit-explicit JSON serialization using `serde_prefixed` (`"5 pF"`) and `PrefixedSeries<Q>`.
//!
//! ```sh
//! cargo run -p thaum-series --features serde --example si_quantities_and_wire_serde
//! ```

use serde::{Deserialize, Serialize};
use thaum::f64::*;
use thaum::serde_prefixed;
use thaum_series::PrefixedSeries;

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct FilterSpec {
    supply: Voltage,
    load_cap: Capacitance,
    #[serde(with = "serde_prefixed::celsius")]
    ambient: Temperature,
    waveform: PrefixedSeries<Voltage>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let supply: Voltage = "1.8 V".parse()?;
    let load_cap: Capacitance = "5 pF".parse()?;
    let r_load: Resistance = "10 kOhm".parse()?;
    let tau: Time = r_load * load_cap;
    let ambient: Temperature = degree_celsius.at(27.0);

    let spec = FilterSpec {
        supply,
        load_cap,
        ambient,
        waveform: PrefixedSeries::<Voltage>::from_si_slice(&[0.0, 0.9, 1.8]),
    };

    let json = serde_json::to_string_pretty(&spec)?;
    println!("Serialized explicit-unit JSON:\n{json}");

    let roundtrip: FilterSpec = serde_json::from_str(&json)?;
    assert_eq!(roundtrip.supply, spec.supply);
    assert!((roundtrip.load_cap.in_unit(farad) - 5e-12).abs() < 1e-24);
    assert!((roundtrip.ambient.in_unit(degree_celsius) - 27.0).abs() < 1e-12);
    assert!((tau.in_unit(second) - 50e-9).abs() < 1e-21);

    // Bare unitless numbers are strictly rejected on deserialization
    let bare_json = r#"{"supply": 1.8, "load_cap": "5 pF", "ambient": "27 degC", "waveform": {"prefix": "", "unit": "V", "values": [0.0]}}"#;
    assert!(serde_json::from_str::<FilterSpec>(bare_json).is_err());

    println!(
        "RC time constant = {:.2} ns at {:.1} degC (bare unitless JSON rejected cleanly)",
        tau.in_unit(second) * 1e9,
        ambient.in_unit(degree_celsius)
    );
    Ok(())
}
