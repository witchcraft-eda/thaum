#![no_main]

use libfuzzer_sys::fuzz_target;
use thaum::f64::{Capacitance, Resistance, Voltage};
use thaum::parsing::spice::{parse_spice, parse_spice_leading_quantity};
use thaum::{Coordinate, DynQuantity, SpiceCaseMode, SpiceDialect};

fuzz_target!(|data: &[u8]| {
    if data.len() > 512 {
        return;
    }

    let Ok(input) = core::str::from_utf8(data) else {
        return;
    };

    let strict = SpiceDialect::new(SpiceCaseMode::StrictSpice);
    let hybrid = SpiceDialect::new(SpiceCaseMode::SiRoundTrip);

    if let Ok(r) = parse_spice::<Resistance>(input) {
        assert!(r.into_si().is_finite());

        let formatted = hybrid.format_quantity(r);
        let rt_hybrid: Resistance = hybrid
            .parse_quantity(&formatted)
            .expect("formatted resistance must round-trip in hybrid dialect");
        let rt_strict: Resistance = strict
            .parse_quantity(&formatted)
            .expect("formatted resistance must round-trip in strict dialect");

        assert_eq!(rt_hybrid.into_si(), r.into_si());
        assert_eq!(rt_strict.into_si(), r.into_si());
    }

    if let Ok(c) = parse_spice::<Capacitance>(input) {
        assert!(c.into_si().is_finite());

        let formatted = hybrid.format_quantity(c);
        let rt_hybrid: Capacitance = hybrid
            .parse_quantity(&formatted)
            .expect("formatted capacitance must round-trip in hybrid dialect");
        let rt_strict: Capacitance = strict
            .parse_quantity(&formatted)
            .expect("formatted capacitance must round-trip in strict dialect");

        assert_eq!(rt_hybrid.into_si(), c.into_si());
        assert_eq!(rt_strict.into_si(), c.into_si());
    }

    for dialect in [strict, hybrid] {
        if let Ok(v) = dialect.parse_quantity::<Voltage>(input) {
            assert!(v.into_si().is_finite());

            let formatted = dialect.format_quantity(v);
            let rt_strict: Voltage = strict
                .parse_quantity(&formatted)
                .expect("formatted voltage must round-trip in strict dialect");
            let rt_hybrid: Voltage = hybrid
                .parse_quantity(&formatted)
                .expect("formatted voltage must round-trip in hybrid dialect");

            assert_eq!(rt_strict.into_si(), v.into_si());
            assert_eq!(rt_hybrid.into_si(), v.into_si());

            let scalar_formatted = dialect.format_scalar(v.into_si());
            let rt_scalar = strict
                .parse_scalar(&scalar_formatted)
                .expect("formatted scalar must round-trip in strict dialect");

            assert_eq!(rt_scalar, v.into_si());
        }

        if let Ok(dq) = DynQuantity::parse_spice_with(dialect, input) {
            assert!(dq.is_finite());

            let _ = dq.to_wire_string();
            let _ = dq.to_ucum_string();
        }
    }

    let _ = parse_spice_leading_quantity::<Voltage>(input);
});
