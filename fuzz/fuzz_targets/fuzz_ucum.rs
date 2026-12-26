#![no_main]

use libfuzzer_sys::fuzz_target;
use thaum::f64::*;
use thaum::ucum::{
    format_ucum_dyn, format_ucum_quantity, format_ucum_temperature, format_ucum_unit,
    parse_ucum_dyn, parse_ucum_quantity, parse_ucum_temperature, parse_ucum_unit,
};

fuzz_target!(|data: &[u8]| {
    let Ok(text) = core::str::from_utf8(data) else {
        return;
    };

    if let Ok(unit) = parse_ucum_unit(text) {
        let canonical = unit.canonical_code();
        let _ = parse_ucum_unit(canonical);
        let _ = format_ucum_unit(unit.dimension(), unit.kind());
        let si = unit.to_si(1.0);
        let _ = unit.from_si(si);
    }

    if let Ok(qty) = parse_ucum_dyn(text) {
        let _ = format_ucum_dyn(&qty);
    }

    if let Ok(temp64) = parse_ucum_temperature::<f64>(text) {
        let _ = format_ucum_temperature(temp64, true);
        let _ = format_ucum_temperature(temp64, false);
    }
    let _ = parse_ucum_temperature::<f32>(text);

    if let Ok(v) = parse_ucum_quantity::<Voltage>(text) {
        let _ = format_ucum_quantity(v);
    }
    let _ = parse_ucum_quantity::<Length>(text);
    let _ = parse_ucum_quantity::<Energy>(text);
    let _ = parse_ucum_quantity::<Pressure>(text);
    let _ = parse_ucum_quantity::<Frequency>(text);
    let _ = parse_ucum_quantity::<Resistance>(text);
    let _ = parse_ucum_quantity::<Velocity>(text);
});
