//! Code generator for `thaum-core` SI quantities, prefixes, units, and arithmetic tables.

use std::{env, fs, path::PathBuf};

#[path = "build/catalog.rs"]
mod catalog;
#[path = "build/exports.rs"]
mod exports;
#[path = "build/generate.rs"]
mod generate;

#[cfg(feature = "model")]
#[path = "build/family.rs"]
mod family;
#[path = "build/registry.rs"]
mod registry;

fn main() {
    let registry = registry::Registry::load();
    let prefixes = catalog::prefixes();
    let units = catalog::units("data/si_units.csv");
    let imperial = catalog::units("data/imperial_units.csv");
    let imperial_exports = exports::collect(&prefixes, &imperial);
    let exports = exports::collect(&prefixes, &units);
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let operations = registry.value_operations();
    let unit_operations = registry.unit_operations(&operations);
    fs::write(
        out.join("physical_kinds.rs"),
        registry.physical_kinds(&unit_operations),
    )
    .unwrap();
    #[cfg(feature = "model")]
    fs::write(
        out.join("quantity_family.rs"),
        family::generate(&registry, &operations, &unit_operations),
    )
    .unwrap();
    fs::write(
        out.join("kinds.rs"),
        registry.kinds_module(|q| {
            let (w, p, d, _) = generate::kind_wire_metadata(&registry, &units, q);
            (w, p, d)
        }),
    )
    .unwrap();
    fs::write(
        out.join("wire_units.rs"),
        generate::wire_units(&registry, &units),
    )
    .unwrap();
    fs::write(
        out.join("si_runtime.rs"),
        generate::runtime(&prefixes, &[units, imperial].concat()),
    )
    .unwrap();
    fs::write(
        out.join("scale_names.rs"),
        generate::scale_names(&exports) + &generate::scale_names(&imperial_exports),
    )
    .unwrap();

    let mut definitions = String::new();
    let si = generate::api(&exports, "si", &mut definitions);
    let imperial = generate::api(&imperial_exports, "imperial", &mut definitions);
    fs::write(out.join("unit_exports.rs"), si + &imperial).unwrap();
    fs::write(out.join("unit_definitions.rs"), definitions).unwrap();
    fs::write(
        out.join("si_tests.rs"),
        generate::tests(&exports, "si") + &generate::tests(&imperial_exports, "imperial"),
    )
    .unwrap();
}
