//! Integration tests for typed aggregates.

use thaum::f64::*;
use thaum_series::{PrefixedSeries, SeriesError};

#[test]
fn integrating_a_power_trace_yields_energy() {
    let power = PrefixedSeries::<Power>::from_parts("k", "W", vec![3.0, 4.0]).unwrap();
    let time = PrefixedSeries::<Time>::from_parts("m", "s", vec![0.0, 2.0]).unwrap();

    let energy: Energy = power.integrate(&time).unwrap();
    assert_eq!(energy, 7.0 * joule);
    assert_eq!(power.mean(), Some(3.5 * kilowatt));
    assert_eq!(power.rms(), Some(12_500_000_f64.sqrt() * watt));
    assert!(matches!(
        power.integrate(&PrefixedSeries::default()),
        Err(SeriesError::LengthMismatch { .. })
    ));
}
