# thaum-signals

Use [`Dbm`] for absolute power levels and [`Decibel`] for gains or losses.
Subtracting two power levels yields a gain. Adding that gain to a power
level yields another power level.

```rust
use thaum::f64::{hertz, volt};
use thaum_signals::{Dbm, Decibel, VoltageNoiseDensity};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input: Dbm = "-30 dBm".parse()?;
    let gain = Decibel::from_power_ratio(100.0);
    let output = input + gain;
    assert_eq!(output, Dbm::new(-10.0));
    assert_eq!(output - input, gain);

    let noise = VoltageNoiseDensity::from_nv_per_rthz(5.0);
    let rms = noise.try_integrated_rms(100.0 * hertz)?;
    assert!((rms.in_unit(volt) - 50e-9).abs() < 1e-20);
    Ok(())
}
```

[`Dbc`] and [`DbcPerHz`] distinguish carrier-relative levels from spectral
densities. [`CurrentNoiseDensity`] and [`VoltageNoiseDensity`] integrate over
a bandwidth to give a current or voltage. [`TempCoPpm`] converts between
parts per million per degree and inverse temperature.

Use `try_integrated_rms` to reject a negative or non-finite bandwidth.
The convenience method `integrated_rms` clamps finite negative bandwidth
to zero. Use `try_thermal_johnson` for checked thermal noise.

Enable the `serde` feature to read and write explicit-unit strings such as
`"-30 dBm"` and `"5 nV/rtHz"`. For a raw `f64` field, use
`#[serde(with = "thaum_signals::serde_prefixed::scalar_f64::db")]`.
The same module provides `dbfs`, `bits` and `v_per_rthz`.
