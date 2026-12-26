#![no_main]

use libfuzzer_sys::fuzz_target;
use thaum::dsi::{
    DsiDistribution, DsiReal, DsiRealDyn, DsiRealList, dsi_unit_to_ucum, parse_dsi_unit,
};
use thaum::f64::*;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = core::str::from_utf8(data) else {
        return;
    };

    let _ = dsi_unit_to_ucum(text);
    let _ = parse_dsi_unit(text);
    let _ = DsiDistribution::parse(text);

    if let Ok(rec) = DsiReal::<Voltage>::from_dsi_json(text) {
        let _ = rec.to_dsi_json();
        let _ = rec.to_dsi_xml();
    }
    if let Ok(rec) = DsiReal::<Voltage>::from_dsi_xml(text) {
        let _ = rec.to_dsi_json();
        let _ = rec.to_dsi_xml();
    }

    let _ = DsiReal::<Length>::from_dsi_json(text);
    let _ = DsiReal::<Length>::from_dsi_xml(text);

    if let Ok(rec) = DsiRealDyn::from_dsi_json(text) {
        let _ = rec.to_dsi_json();
        let _ = rec.to_dsi_xml();
        let _ = rec.try_into_typed::<Voltage>();
    }
    if let Ok(rec) = DsiRealDyn::from_dsi_xml(text) {
        let _ = rec.to_dsi_json();
        let _ = rec.to_dsi_xml();
        let _ = rec.try_into_typed::<Voltage>();
    }

    if let Ok(list) = DsiRealList::<Voltage>::from_dsi_json(text) {
        let _ = list.to_dsi_json();
        let _ = list.to_dsi_xml();
    }
    if let Ok(list) = DsiRealList::<Voltage>::from_dsi_xml(text) {
        let _ = list.to_dsi_json();
        let _ = list.to_dsi_xml();
    }
});
