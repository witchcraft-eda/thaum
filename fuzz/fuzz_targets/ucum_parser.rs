#![no_main]

use libfuzzer_sys::fuzz_target;
use thaum::f64::{Length, Voltage};
use thaum::ucum::{
    format_ucum_quantity, format_ucum_temperature, parse_ucum_quantity, parse_ucum_temperature,
    parse_ucum_unit,
};
use thaum::{Coordinate, DynQuantity};

fuzz_target!(|data: &[u8]| {
    if data.len() > 512 {
        return;
    }

    let Ok(input) = core::str::from_utf8(data) else {
        return;
    };

    if let Ok(unit) = parse_ucum_unit(input) {
        assert!(unit.scale().is_finite() && unit.scale() > 0.0);

        let _ = parse_ucum_unit(unit.canonical_code());
    }

    if let Ok(len) = parse_ucum_quantity::<Length>(input) {
        assert!(len.into_si().is_finite());

        let formatted = format_ucum_quantity(len).expect("finite length must format as UCUM");
        let rt: Length =
            parse_ucum_quantity(&formatted).expect("formatted UCUM length must round-trip cleanly");

        assert_eq!(rt.into_si(), len.into_si());
    }

    if let Ok(v) = parse_ucum_quantity::<Voltage>(input) {
        assert!(v.into_si().is_finite());

        let formatted = format_ucum_quantity(v).expect("finite voltage must format as UCUM");
        let rt: Voltage = parse_ucum_quantity(&formatted)
            .expect("formatted UCUM voltage must round-trip cleanly");

        assert_eq!(rt.into_si(), v.into_si());
    }

    if let Ok(temp) = parse_ucum_temperature::<f64>(input) {
        assert!(temp.as_kelvin().is_finite());

        let _ = format_ucum_temperature(temp, false);
        let _ = format_ucum_temperature(temp, true);
    }

    if let Ok(dq) = DynQuantity::parse_ucum(input) {
        assert!(dq.is_finite());

        let formatted = dq
            .to_ucum_string()
            .expect("finite DynQuantity must format as UCUM");

        if !dq.dimension().to_exponents().contains(&i16::MIN) {
            let rt = DynQuantity::parse_ucum(&formatted)
                .expect("formatted UCUM DynQuantity must round-trip cleanly");

            assert_eq!(rt.dimension(), dq.dimension());
            assert_eq!(rt.si(), dq.si());
        } else {
            let _ = DynQuantity::parse_ucum(&formatted);
        }
    }
});
