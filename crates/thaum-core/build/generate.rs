use super::catalog::{Prefix, Unit};
use super::exports::Exports;
use super::registry::Registry;
use std::fmt::Write;

/// Resolve `(wire_base_symbol, wire_prefixable, display_symbol, snake_id)` for a kind.
pub fn kind_wire_metadata<'a>(
    registry: &'a Registry,
    units: &'a [Unit],
    q: &'a super::registry::Quantity,
) -> (&'a str, bool, &'a str, String) {
    let symbol = units.iter().find(|u| {
        u.prefixable
            && u.scale == 1.0
            && u.offset.is_none()
            && registry.aliases.get(&u.quantity).unwrap_or(&u.quantity) == &q.kind
    });
    let wire_base = symbol.map_or(q.unit.as_str(), |u| u.code_symbol.as_str());
    let display_symbol = symbol.map_or(q.unit.as_str(), |u| u.symbol.as_str());
    let mut id = String::new();
    for ch in q.kind.chars() {
        if ch.is_ascii_uppercase() && !id.is_empty() {
            id.push('_');
        }
        id.push(ch.to_ascii_lowercase());
    }
    (wire_base, symbol.is_some(), display_symbol, id)
}

/// Prefer a coherent, prefixable symbol (including Hz for the Frequency alias).
/// Compound units, kg and differences keep the registry's canonical spelling.
pub fn wire_units(registry: &Registry, units: &[Unit]) -> String {
    let mut out = String::from("impl_prefixed_units! {\n");
    for q in &registry.quantities {
        let (base, prefixable, _, id) = kind_wire_metadata(registry, units, q);
        writeln!(out, "    {} => ({base:?}, {prefixable}, {id:?}),", q.kind).unwrap();
    }
    out.push_str("}\n");
    out
}

pub fn runtime(prefixes: &[Prefix], units: &[Unit]) -> String {
    let mut runtime = String::from(
        "// Generated from the built-in unit catalogs. Do not edit.\n/// An SI decimal prefix, from quetta to quecto.\n",
    );
    let variants: Vec<_> = prefixes
        .iter()
        .map(|p| {
            let mut name = p.name.clone();
            name[..1].make_ascii_uppercase();
            name
        })
        .collect();
    runtime.push_str("#[derive(Clone, Copy, Debug, PartialEq, Eq)]\npub enum SiPrefix {\n");
    for (variant, prefix) in variants.iter().zip(prefixes) {
        writeln!(
            runtime,
            "    /// SI prefix `{}` (`{}`, `10^{}`).\n    {variant},",
            prefix.name, prefix.symbol, prefix.exponent
        )
        .unwrap();
    }
    runtime.push_str("}\n\n");
    writeln!(
        runtime,
        "impl SiPrefix {{
    /// All 24 SI decimal prefixes.
    pub const ALL: [Self; 24] = [
        {}
    ];
",
        variants
            .iter()
            .map(|v| format!("Self::{v}"))
            .collect::<Vec<_>>()
            .join(",\n        ")
    )
    .unwrap();
    for (method, ty, doc) in [
        (
            "name",
            "&'static str",
            "Return the lowercase SI prefix name.",
        ),
        (
            "symbol",
            "&'static str",
            "Return the standard SI prefix symbol.",
        ),
        (
            "exponent",
            "i8",
            "Return the base-10 exponent of this prefix.",
        ),
    ] {
        writeln!(
            runtime,
            "    /// {doc}\n    pub const fn {method}(self) -> {ty} {{
        match self {{"
        )
        .unwrap();
        for (variant, prefix) in variants.iter().zip(prefixes) {
            let value = match method {
                "name" => format!("{:?}", prefix.name),
                "symbol" => format!("{:?}", prefix.symbol),
                _ => prefix.exponent.to_string(),
            };
            writeln!(runtime, "            Self::{variant} => {value},").unwrap();
        }
        runtime.push_str("        }\n    }\n\n");
    }
    runtime.push_str("    /// Return the base-10 scaling factor `10^exponent`.\n    pub const fn factor(self) -> f64 {\n        match self {\n");
    for (variant, prefix) in variants.iter().zip(prefixes) {
        writeln!(
            runtime,
            "            Self::{variant} => 1e{},",
            prefix.exponent
        )
        .unwrap();
    }
    runtime.push_str("        }\n    }\n}\n\nconst DEFINITIONS: &[Definition] = &[\n");
    for unit in units {
        let scale = scale_literal(unit.scale);
        let offset = unit.offset;
        let names: Vec<_> = std::iter::once(unit.name.as_str())
            .chain(unit.name_aliases.iter().map(String::as_str))
            .collect();
        let unit_symbols: Vec<_> = std::iter::once(unit.symbol.as_str())
            .chain(std::iter::once(unit.code_symbol.as_str()))
            .chain(unit.symbol_aliases.iter().map(String::as_str))
            .collect();
        let exact_pow10 = if unit.exact.0 == 1 && unit.exact.1 == 1 && unit.exact.3 == 0 {
            Some(unit.exact.2)
        } else {
            None
        };
        writeln!(
            runtime,
            "    Definition {{
        kind: core::any::TypeId::of::<crate::f64::{}>(),
        names: &{names:?},
        symbols: &{unit_symbols:?},
        dimension: Dimension::{},
        scale: {scale},
        exact_pow10: {exact_pow10:?},
        prefixable: {},
        offset: {offset:?},
        #[cfg(feature=\"exact\")] exact: crate::exact::Scale::exact{:?},
        #[cfg(feature=\"exact\")] exact_offset: {},
    }},",
            unit.quantity,
            unit.dimension,
            unit.prefixable,
            unit.exact,
            unit.exact_offset
                .map(|v| format!("Some(crate::exact::Scale::exact{v:?})"))
                .unwrap_or("None".into()),
        )
        .unwrap();
    }
    runtime.push_str("];\n");
    runtime
}

pub fn scale_names(exports: &Exports) -> String {
    let mut out = String::new();

    for (name, export) in &exports.units {
        if *name != export.canonical {
            continue;
        }

        let ty = name
            .split('_')
            .map(|word| {
                let mut word = word.to_owned();
                if let Some(first) = word.get_mut(..1) {
                    first.make_ascii_uppercase();
                }
                word
            })
            .collect::<String>();

        let marker = format!("crate::unit::markers::{name}");
        let spec = if export.offset.is_some() {
            marker
        } else {
            format!("crate::unit::Named<{marker}>")
        };
        writeln!(out, "/// Scale of `{name}`.\npub type {ty} = {spec};").unwrap();
    }
    out
}

pub fn api(exports: &Exports, namespace: &str, definitions: &mut String) -> String {
    let Exports {
        units: exports,
        symbols,
    } = exports;
    let mut api = format!(
        "// Generated from the {namespace} catalog. Do not edit.
macro_rules! {namespace}_unit_constants {{
    () => {{
",
    );
    for (name, export) in exports {
        let quantity = &export.quantity;
        let symbol = &export.symbol;
        let canonical = &export.canonical;
        writeln!(
            api,
            "        #[doc = {:?}]\n        #[allow(non_upper_case_globals)]",
            format!("Unit `{}`; normalized to SI internally.", export.input)
        )
        .unwrap();
        if let Some(offset) = export.offset {
            if name == canonical {
                writeln!(
                    definitions,
                    "#[derive(Clone, Copy, Debug)]
                    pub enum {name} {{}}
                    impl crate::TemperatureScale for {name} {{
                        type Difference = super::Named<delta_{name}>;
                        const UNIT: crate::TemperatureUnit<(), Self> =
                            crate::TemperatureUnit::new({:?}, {offset:?}, {symbol:?})
                                .with_definition({:?}, {:?});
                    }}",
                    export.scale,
                    export.exact,
                    export.exact_offset.unwrap(),
                )
                .unwrap();
            }
            writeln!(
                api,
                "        pub const {name}: crate::TemperatureUnit<{quantity}, crate::unit::markers::{canonical}> =
                <crate::unit::markers::{canonical} as crate::TemperatureScale>::UNIT.retype();\n",
            )
            .unwrap();
        } else {
            // All spellings of the same unit share one scale type.
            if name == canonical {
                writeln!(
                definitions,
                "pub enum {name} {{}}
                impl super::Entry for {name} {{
                    type Single = crate::f32::{quantity};
                    type Double = crate::f64::{quantity};
                    const SYMBOL: &'static str = {symbol:?};
                    const SCALE: super::RuntimeScale = super::RuntimeScale::new({}).with_definition({:?});
                }}",
                scale_literal(export.scale),
                export.exact,
            )
            .unwrap();
            }
            writeln!(
                api,
                "        pub const {name}: crate::Unit<{quantity}, crate::unit::Named<crate::unit::markers::{canonical}>> = crate::Unit::named();\n",
            )
            .unwrap();
        }
    }
    api.push_str(
        "        /// Short unit symbols, scoped for explicit imports. Micro uses ASCII `u` in Rust identifiers.
        pub mod symbols {
",
    );
    for (symbol, name) in symbols {
        writeln!(
            api,
            "            pub use super::{name} as {};",
            ident(symbol)
        )
        .unwrap();
    }
    api.push_str("        }\n    };\n}\n");
    api
}

pub fn tests(exports: &Exports, namespace: &str) -> String {
    let Exports {
        units: exports,
        symbols,
    } = exports;
    // Exhaustive, generated cross-check of exports, aliases, and the shared parser.
    // Independent integration tests validate the underlying SI definitions.
    let mut exact = format!(
        r#"#[cfg(feature = "exact")]
#[doc(hidden)]
#[macro_export]
macro_rules! __thaum_check_{namespace} {{ ($check:ident) => {{
"#
    );
    let mut tests = format!(
        "#[cfg(all(test, feature = \"alloc\"))]\nmod generated_{namespace}_catalog_tests {{\n"
    );
    for scalar in ["f32", "f64"] {
        let unit_path = if namespace == "si" {
            format!("crate::{scalar}")
        } else {
            format!("crate::{scalar}::{namespace}")
        };
        writeln!(
            tests,
            "    #[test]\n    fn every_export_and_symbol_{scalar}() {{"
        )
        .unwrap();
        for (name, export) in exports {
            let input = format!("1 {}", export.input);
            let quantity = &export.quantity;

            let path = unit_path.replacen("crate", "$crate", 1);
            writeln!(
                exact,
                "$check!($crate::{scalar}::{quantity}, {input:?}, {path}::{name}, 1.0_{scalar});"
            )
            .unwrap();
            let expected = export.scale + export.offset.unwrap_or(0.0);
            let representable = scalar == "f64"
                || ((expected as f32).is_finite() && (expected == 0.0 || expected as f32 != 0.0));
            if !representable {
                writeln!(
                    tests,
                    "        assert!({input:?}.parse::<crate::{scalar}::{quantity}>().is_err());
        let _ = {unit_path}::{name};
",
                )
                .unwrap();
            } else {
                let construct = if export.offset.is_some() {
                    format!("{unit_path}::{name}.at(1.0)")
                } else {
                    format!("1.0_{scalar} * {unit_path}::{name}")
                };
                writeln!(
                    tests,
                    "        {{
            let parsed: crate::{scalar}::{quantity} = {input:?}.parse().unwrap();
            assert_eq!(parsed, {construct}, {name:?});
        }}
",
                )
                .unwrap();
            }
        }
        for symbol in symbols.keys() {
            writeln!(
                tests,
                "        let _ = {unit_path}::symbols::{};",
                ident(symbol)
            )
            .unwrap();
        }
        tests.push_str("    }\n\n");
    }
    tests.push_str("}\n");
    tests.push_str(&exact);
    tests.push_str("}; }\n");
    tests
}

fn ident(name: &str) -> String {
    if [
        "as", "in", "do", "if", "fn", "mod", "type", "use", "ref", "mut", "self", "Self", "gen",
    ]
    .contains(&name)
    {
        format!("r#{name}")
    } else {
        name.to_owned()
    }
}

fn scale_literal(value: f64) -> String {
    if value == std::f64::consts::TAU {
        "core::f64::consts::TAU".to_owned()
    } else {
        format!("{value:?}")
    }
}
