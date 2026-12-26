#![no_main]

use libfuzzer_sys::fuzz_target;
use thaum::f64::*;
use thaum::{DynQuantity, SpiceDialect};

fuzz_target!(|data: &[u8]| {
    let Ok(text) = core::str::from_utf8(data) else {
        return;
    };

    for dialect in [SpiceDialect::strict(), SpiceDialect::hybrid()] {
        let _ = dialect.parse_suffix(text);

        if let Some((val, _tail)) = dialect.parse_scalar_with_tail(text) {
            assert!(
                val.is_finite(),
                "SPICE parser returned non-finite scalar for {text:?}"
            );
            let formatted = dialect.format_scalar(val);
            let reparsed = dialect.parse_scalar(&formatted);
            assert!(
                reparsed.is_some(),
                "format_scalar({val:?}) -> {formatted:?} failed to re-parse under {dialect:?}"
            );
        }

        if let Some((val, _tail)) = dialect.parse_leading_with_tail(text) {
            assert!(
                val.is_finite(),
                "SPICE leading parser returned non-finite scalar for {text:?}"
            );
        }

        if let Ok(v) = dialect.parse_quantity::<Voltage>(text) {
            assert!(v.is_finite());
            let formatted = dialect.format_quantity(v);
            let _ = dialect.parse_quantity::<Voltage>(&formatted);
        }
        let _ = dialect.parse_quantity::<Resistance>(text);
        let _ = dialect.parse_quantity::<Capacitance>(text);
        let _ = dialect.parse_quantity::<Inductance>(text);
        let _ = dialect.parse_quantity::<Frequency>(text);
        let _ = dialect.parse_quantity::<Current>(text);
        let _ = dialect.parse_quantity::<Time>(text);
        let _ = dialect.parse_quantity::<Length>(text);

        let _ = dialect.parse_leading_quantity::<Voltage>(text);
        let _ = dialect.parse_leading_quantity::<Resistance>(text);
        let _ = DynQuantity::parse_spice_with(dialect, text);
    }

    let _ = text.parse::<Voltage>();
    let _ = text.parse::<Resistance>();
    let _ = text.parse::<Temperature>();
});
