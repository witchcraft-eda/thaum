#![no_main]

use libfuzzer_sys::fuzz_target;
use thaum::Coordinate;
use thaum::dsi::{DsiReal, DsiRealDyn, DsiRealList, dsi_unit_to_ucum, parse_dsi_unit};
use thaum::f64::Voltage;
use thaum::ucum::parse_ucum_unit;

fuzz_target!(|data: &[u8]| {
    if data.len() > 2048 {
        return;
    }

    let Ok(input) = core::str::from_utf8(data) else {
        return;
    };

    if let Ok(ucum) = dsi_unit_to_ucum(input) {
        let parsed = parse_ucum_unit(&ucum).expect("translated D-SI unit must be valid UCUM");

        assert!(parsed.scale().is_finite() && parsed.scale() > 0.0);
    }

    let _ = parse_dsi_unit(input);

    if let Ok(rec) = DsiReal::<Voltage>::from_dsi_xml(input) {
        assert!(rec.value().into_si().is_finite());

        if let Ok(xml) = rec.to_dsi_xml() {
            let _ = DsiReal::<Voltage>::from_dsi_xml(&xml);
        }

        if let Ok(json) = rec.to_dsi_json() {
            let _ = DsiReal::<Voltage>::from_dsi_json(&json);
        }
    }

    if let Ok(rec) = DsiReal::<Voltage>::from_dsi_json(input) {
        assert!(rec.value().into_si().is_finite());

        if let Ok(xml) = rec.to_dsi_xml() {
            let _ = DsiReal::<Voltage>::from_dsi_xml(&xml);
        }

        if let Ok(json) = rec.to_dsi_json() {
            let _ = DsiReal::<Voltage>::from_dsi_json(&json);
        }
    }

    if let Ok(rec) = DsiRealDyn::from_dsi_xml(input) {
        assert!(rec.value().is_finite());

        if let Ok(xml) = rec.to_dsi_xml() {
            let _ = DsiRealDyn::from_dsi_xml(&xml);
        }

        if let Ok(json) = rec.to_dsi_json() {
            let _ = DsiRealDyn::from_dsi_json(&json);
        }
    }

    if let Ok(rec) = DsiRealDyn::from_dsi_json(input) {
        assert!(rec.value().is_finite());

        if let Ok(xml) = rec.to_dsi_xml() {
            let _ = DsiRealDyn::from_dsi_xml(&xml);
        }

        if let Ok(json) = rec.to_dsi_json() {
            let _ = DsiRealDyn::from_dsi_json(&json);
        }
    }

    if let Ok(list) = DsiRealList::<Voltage>::from_dsi_xml(input) {
        let _ = list.to_dsi_xml();
        let _ = list.to_dsi_json();
    }

    if let Ok(list) = DsiRealList::<Voltage>::from_dsi_json(input) {
        let _ = list.to_dsi_xml();
        let _ = list.to_dsi_json();
    }
});
