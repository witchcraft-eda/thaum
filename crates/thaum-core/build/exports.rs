use super::catalog::{Prefix, Unit};
use std::collections::BTreeMap;

#[derive(Clone)]
pub(super) struct Export {
    pub canonical: String,
    pub quantity: String,
    pub scale: f64,
    pub exact: (u128, u128, i16, i16),
    pub exact_offset: Option<(u128, u128, i16, i16)>,
    pub offset: Option<f64>,
    pub input: String,
    pub symbol: String,
}

fn insert(exports: &mut BTreeMap<String, Export>, name: String, value: Export) {
    if let Some(previous) = exports.get(&name) {
        assert!(
            previous.quantity == value.quantity
                && previous.scale == value.scale
                && previous.exact == value.exact
                && previous.exact_offset == value.exact_offset
                && previous.offset == value.offset,
            "conflicting unit constant {name}"
        );
    } else {
        exports.insert(name, value);
    }
}

fn insert_symbol(
    symbols: &mut BTreeMap<String, String>,
    exports: &BTreeMap<String, Export>,
    symbol: String,
    name: String,
) {
    if let Some(previous) = symbols.get(&symbol) {
        let a = &exports[previous];
        let b = &exports[&name];
        assert!(
            a.quantity == b.quantity
                && a.scale == b.scale
                && a.offset == b.offset
                && a.exact == b.exact
                && a.exact_offset == b.exact_offset,
            "conflicting unit symbol {symbol}"
        );
    } else {
        symbols.insert(symbol, name);
    }
}

pub(super) struct Exports {
    pub units: BTreeMap<String, Export>,
    pub symbols: BTreeMap<String, String>,
}

pub(super) fn collect(prefixes: &[Prefix], units: &[Unit]) -> Exports {
    let mut exports = BTreeMap::new();
    let mut symbols = BTreeMap::new();

    for unit in units {
        let scale = unit.scale;
        let offset = unit.offset;
        let names: Vec<_> = std::iter::once(unit.name.as_str())
            .chain(unit.name_aliases.iter().map(String::as_str))
            .collect();
        let mut multipliers = vec![(String::new(), String::new(), String::new(), 1.0, 0)];

        if unit.prefixable {
            for p in prefixes {
                multipliers.push((
                    p.name.clone(),
                    p.name.clone(),
                    p.code_symbol.clone(),
                    p.factor(),
                    i16::from(p.exponent),
                ));

                if p.name == "deca" {
                    multipliers.push(("deka".into(), "deca".into(), p.code_symbol.clone(), 1e1, 1));
                }
            }
        }

        for (prefix, canonical_prefix, code_prefix, factor, exponent) in multipliers {
            let canonical = format!("{canonical_prefix}{}", unit.name);
            let symbol = format!("{code_prefix}{}", unit.code_symbol);
            let value = Export {
                canonical: canonical.clone(),
                quantity: unit.quantity.clone(),
                scale: scale * factor,
                exact: (
                    unit.exact.0,
                    unit.exact.1,
                    unit.exact.2 + exponent,
                    unit.exact.3,
                ),
                exact_offset: unit.exact_offset,
                offset,
                input: format!("{code_prefix}{}", unit.symbol),
                symbol: format!(
                    "{}{}",
                    if code_prefix == "u" {
                        "µ"
                    } else {
                        &code_prefix
                    },
                    unit.symbol
                ),
            };

            for name in &names {
                insert(&mut exports, format!("{prefix}{name}"), value.clone());
            }
            insert_symbol(&mut symbols, &exports, symbol, canonical.clone());

            for alias in unit.symbol_aliases.iter().filter(|alias| alias.is_ascii()) {
                insert_symbol(
                    &mut symbols,
                    &exports,
                    format!("{code_prefix}{alias}"),
                    canonical.clone(),
                );
            }

            if offset.is_some() {
                let delta = Export {
                    canonical: format!("delta_{canonical}"),
                    quantity: "TemperatureDifference".into(),
                    scale: scale * factor,
                    exact: value.exact,
                    exact_offset: None,
                    offset: None,
                    input: format!("delta_{code_prefix}{}", unit.symbol),
                    symbol: format!("Δ{}", value.symbol),
                };

                for name in &names {
                    insert(&mut exports, format!("delta_{prefix}{name}"), delta.clone());
                }
                insert_symbol(
                    &mut symbols,
                    &exports,
                    format!("delta_{code_prefix}{}", unit.code_symbol),
                    format!("delta_{canonical}"),
                );
            }

            // Prefixes are part of the length unit before squaring/cubing it.
            if unit.name == "meter" && !prefix.is_empty() {
                for (power, word, quantity) in [(2, "square", "Area"), (3, "cubic", "Volume")] {
                    let canonical_area = format!("{word}_{canonical}");
                    let value = Export {
                        canonical: canonical_area.clone(),
                        quantity: quantity.into(),
                        scale: factor.powi(power),
                        exact: (1, 1, exponent * power as i16, 0),
                        exact_offset: None,
                        offset: None,
                        input: format!("{code_prefix}m^{power}"),
                        symbol: format!("{}^{power}", value.symbol),
                    };

                    insert(
                        &mut exports,
                        format!("{word}_{prefix}{}", unit.name),
                        value.clone(),
                    );
                    insert(&mut exports, format!("{word}_{prefix}metre"), value);
                    insert_symbol(
                        &mut symbols,
                        &exports,
                        format!("{code_prefix}m{power}"),
                        canonical_area,
                    );
                }
            }
        }
    }
    Exports {
        units: exports,
        symbols,
    }
}
