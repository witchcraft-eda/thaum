//! Fuzz target exercising `thaum::expr` parsing, dimensional inference, simplification,
//! symbolic differentiation, and Buckingham Pi solving under arbitrary byte inputs.

#![no_main]

use std::collections::BTreeMap;

use libfuzzer_sys::fuzz_target;
use thaum::DynQuantity;
use thaum::expr::{DimEnv, PiVariable, TypedExpr, solve_buckingham_pi};
use thaum::f64::*;
use thaum::parsing::Dimension;

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > 512 {
        return;
    }

    let Ok(input) = core::str::from_utf8(data) else {
        return;
    };

    let env = DimEnv::new()
        .bind("V", Dimension::VOLTAGE)
        .bind("I", Dimension::CURRENT)
        .bind("R", Dimension::RESISTANCE)
        .bind("L", Dimension::INDUCTANCE)
        .bind("C", Dimension::CAPACITANCE)
        .bind("f", Dimension::INVERSE_TIME)
        .bind("x", Dimension::DIMENSIONLESS);

    if let Ok(compiled) = TypedExpr::compile(input, &env) {
        let simplified = compiled.simplify();

        assert_eq!(simplified.dimension(), compiled.dimension());

        let mut values = BTreeMap::new();
        values.insert("V".to_owned(), DynQuantity::from(3.3 * volt));
        values.insert("I".to_owned(), DynQuantity::from(1.5e-3 * ampere));
        values.insert("R".to_owned(), DynQuantity::from(1_000.0 * ohm));
        values.insert("L".to_owned(), DynQuantity::from(1.0e-6 * henry));
        values.insert("C".to_owned(), DynQuantity::from(1.0e-9 * farad));
        values.insert("f".to_owned(), DynQuantity::from(1.0e6 * hertz));
        values.insert(
            "x".to_owned(),
            DynQuantity::from_si(0.75, Dimension::DIMENSIONLESS),
        );

        if let (Ok(v1), Ok(v2)) = (compiled.evaluate(&values), simplified.evaluate(&values)) {
            assert_eq!(v1.dimension(), v2.dimension());
            assert!(v1.is_finite() && v2.is_finite());
        }

        if let Ok(dv) = compiled.differentiate("V") {
            let _ = dv.evaluate(&values);
        }
    }

    // Exercise Buckingham Pi solver on small variable subsets selected from input bytes.
    let pool = [
        ("rho", Dimension::MASS_DENSITY),
        ("v", Dimension::VELOCITY),
        ("L", Dimension::LENGTH),
        ("mu", Dimension::DYNAMIC_VISCOSITY),
        ("f", Dimension::INVERSE_TIME),
        ("C", Dimension::CAPACITANCE),
        ("R", Dimension::RESISTANCE),
    ];

    let mask = data[0];
    let vars: Vec<PiVariable> = pool
        .iter()
        .enumerate()
        .filter(|(i, _)| (mask & (1_u8 << (i % 7))) != 0)
        .map(|(_, &(name, dim))| PiVariable::new(name, dim))
        .collect();

    if let Ok(res) = solve_buckingham_pi(&vars) {
        assert!(res.rank <= vars.len());
        assert_eq!(res.groups.len(), vars.len() - res.rank);
    }
});
