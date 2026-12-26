//! Integration tests for readings.

use thaum::f32::*;
use thaum_series::{PrefixedSeries, UnitSeries};

#[test]
fn series_preserves_raw_samples_and_empty_headers() {
    let readings = [millimeter.reading(127.0), millimeter.reading(251.0)];
    let series = PrefixedSeries::from_readings(&readings).unwrap();

    assert_eq!(series.prefix(), "m");
    assert_eq!(series.unit(), "m");
    assert_eq!(series.values(), &[127.0, 251.0]);
    assert!(series.iter_readings(millimeter).eq(readings));
    assert_eq!(series.iter_readings(meter).next().unwrap().raw(), 0.127);
    assert_ne!(
        series.get_quantity(0).unwrap().in_unit(millimeter),
        readings[0].raw()
    );

    let empty = PrefixedSeries::from_readings(&readings[..0]).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.unit_label(), "mm");

    let runtime = UnitSeries::from_prefixed(&series);
    assert_eq!(runtime.to_si_vec().unwrap(), series.to_si_vec());

    #[cfg(feature = "serde")]
    {
        let encoded = serde_json::to_string(&runtime).unwrap();
        let decoded: PrefixedSeries<Length> = serde_json::from_str(&encoded).unwrap();
        assert!(decoded.iter_readings(millimeter).eq(readings));
    }
}

#[test]
fn compounds_keep_their_header_and_validate_each_sample() {
    let unit = millimeter / second;
    let readings = [unit.reading(127.0), unit.reading(-0.0)];
    let series = PrefixedSeries::from_readings(&readings).unwrap();
    assert_eq!(series.unit_label(), "mm/s");
    assert!(series.iter_readings(unit).eq(readings));
    assert!(
        series
            .iter_readings(unit)
            .next_back()
            .unwrap()
            .raw()
            .is_sign_negative()
    );

    let invalid = [unit.reading(1.0), unit.reading(f32::NAN)];
    assert!(
        PrefixedSeries::from_readings(&invalid)
            .unwrap_err()
            .to_string()
            .contains("index 1")
    );
}

#[test]
fn temperature_deltas_survive_storage_without_an_origin_shift() {
    let delta = celsius.reading(20.00001) - celsius.reading(20.0);
    let series = PrefixedSeries::from_readings(&[delta]).unwrap();
    assert_eq!(series.unit_label(), "delta_degC");
    assert_eq!(series.iter_readings(delta_celsius).next(), Some(delta));
    assert!(UnitSeries::from_prefixed(&series).to_celsius_vec().is_err());
}

#[test]
fn application_units_export_with_portable_headers() {
    thaum::define_unit! {
        gauge as Gauge: Length {
            symbol: "track_gauge",
            scale: 1.435 * thaum::f64::meter,
        }
    }

    let samples = [gauge.reading(1.0), gauge.reading(2.0)];
    let series = PrefixedSeries::from_readings(&samples).unwrap();
    assert_eq!(series.unit(), "m");
    assert!(series.iter_readings(gauge).eq(samples));
}

#[test]
fn checked_bulk_conversions_report_the_source_index_and_preserve_the_output() {
    use thaum::ReadingError;
    use thaum_series::SeriesError;

    let series = PrefixedSeries::<Voltage>::from_parts("", "V", vec![1.0, 1e35, 1e-42]).unwrap();
    let overflow = SeriesError::Conversion {
        index: 1,
        source: ReadingError::Overflow,
    };
    let mut buffer = [42.; 3];
    assert_eq!(series.try_readings(microvolt), Err(overflow.clone()));
    assert_eq!(
        series.try_convert_into(microvolt, &mut buffer),
        Err(overflow)
    );
    assert_eq!(buffer, [42.; 3]);
    assert_eq!(
        series.try_iter_readings(megavolt).next_back().unwrap(),
        Err(SeriesError::Conversion {
            index: 2,
            source: ReadingError::Underflow
        })
    );
    assert!(matches!(
        series.try_convert_into(volt, &mut buffer[..1]),
        Err(SeriesError::OutputLength { .. })
    ));

    let exact = PrefixedSeries::<Voltage>::from_parts("m", "V", vec![1.0, -0.0, 3.5]).unwrap();
    exact.try_convert_into(millivolt, &mut buffer).unwrap();
    assert_eq!(buffer.map(f32::to_bits), [1.0, -0.0, 3.5].map(f32::to_bits));
    assert_eq!(
        exact.try_readings(millivolt).unwrap(),
        buffer.map(|x| millivolt.reading(x))
    );
}

#[test]
fn catalog_import_resolves_aliases_and_compounds_without_global_state() {
    use thaum::{Catalog, f64::*};
    use thaum_series::SeriesUnit;
    thaum::define_unit! {
        span as Span: Length { symbol: "track_span", scale: 2.0 * meter }
    }
    let catalog = Catalog::si().with_unit(span).unwrap();
    let header = SeriesUnit::parse_with_catalog("track_span", &catalog).unwrap();
    assert_eq!(header.unit(), "track_span");
    assert_eq!(
        header.series(vec![1.0, 2.0]).unwrap().to_si_vec().unwrap(),
        [2.0, 4.0]
    );
    assert_eq!(header.series(vec![3.0]).unwrap().unit(), "m");
    let speed = PrefixedSeries::<Velocity>::from_catalog(&catalog, "track_span/s", &[2.0]).unwrap();
    assert_eq!(speed.to_si_vec(), [4.0]);
    assert!(PrefixedSeries::<Time>::from_catalog(&catalog, "track_span", &[2.0]).is_err());
    assert!(SeriesUnit::parse("track_span").is_err());
}
