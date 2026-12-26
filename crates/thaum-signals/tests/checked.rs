//! Integration tests for checked.

use thaum::f64::*;
use thaum_signals::{CurrentNoiseDensity, NoiseError, VoltageNoiseDensity};

#[test]
fn invalid_inputs_are_distinct_from_silence() {
    let v = VoltageNoiseDensity::try_from_psd_v2_per_hz(1.0).unwrap();
    assert_eq!(v.try_integrated_rms(0.0 * hertz), Ok(0.0 * volt));
    assert_eq!(
        v.try_integrated_rms(-1.0 * hertz),
        Err(NoiseError::Invalid("bandwidth"))
    );
    assert!(VoltageNoiseDensity::try_thermal_johnson(1.0 * ohm, kelvin.at(-1.0)).is_err());
    assert!(CurrentNoiseDensity::try_thermal_johnson(0.0 * ohm, kelvin.at(300.0)).is_err());
    assert!(CurrentNoiseDensity::try_from_psd_a2_per_hz(-1.0).is_err());
}
