//! Validated nominal quantities and relationships. Every arithmetic emitter uses
//! the same expanded operations; dimensions never infer a nominal relationship.
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

pub type Operations = BTreeSet<(String, &'static str, String, String)>;

pub struct Quantity {
    pub kind: String,
    pub label: String,
    pub dimension: String,
    pub unit: String,
}

pub struct Registry {
    pub quantities: Vec<Quantity>,
    pub aliases: BTreeMap<String, String>,
    pub rates: BTreeMap<String, String>,
    pub operations: Operations,
    pub geometry: Operations,
    pub roots: BTreeMap<String, String>,
}

fn records<const N: usize>(text: &str) -> Result<Vec<[String; N]>, String> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty() && !line.starts_with('#'))
        .map(|(i, line)| {
            line.split(',')
                .map(|s| s.trim().to_owned())
                .collect::<Vec<_>>()
                .try_into()
                .map_err(|_| format!("line {}: expected {N} columns", i + 1))
        })
        .collect()
}

fn identifier(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn add(ops: &mut Operations, a: &str, op: &'static str, b: &str, c: &str) -> Result<(), String> {
    if let Some(previous) = ops
        .iter()
        .find(|(left, operator, right, _)| left == a && *operator == op && right == b)
    {
        return Err(format!(
            "duplicate or conflicting relationship: {a} {op} {b} -> {c}; already -> {}",
            previous.3
        ));
    }
    ops.insert((a.to_owned(), op, b.to_owned(), c.to_owned()));
    Ok(())
}

impl Registry {
    pub fn load() -> Self {
        for path in ["data/quantities.csv", "data/relationships.csv"] {
            println!("cargo:rerun-if-changed={path}");
        }
        Self::parse(
            &std::fs::read_to_string("data/quantities.csv").unwrap(),
            &std::fs::read_to_string("data/relationships.csv").unwrap(),
        )
        .unwrap_or_else(|error| panic!("invalid quantity registry: {error}"))
    }

    pub fn parse(quantities: &str, relationships: &str) -> Result<Self, String> {
        let mut result = Self {
            quantities: Vec::new(),
            aliases: BTreeMap::new(),
            rates: BTreeMap::new(),
            operations: BTreeSet::new(),
            geometry: BTreeSet::new(),
            roots: BTreeMap::new(),
        };
        let mut kinds = BTreeSet::from(["Number".to_owned(), "Temperature".to_owned()]);
        for [kind, label, dimension, unit, rate, aliases] in records::<6>(quantities)? {
            if !identifier(&kind)
                || !identifier(&dimension)
                || label.is_empty()
                || unit.is_empty()
                || !kinds.insert(kind.clone())
            {
                return Err(format!("invalid or duplicate quantity: {kind}"));
            }
            if !rate.is_empty() {
                result.rates.insert(kind.clone(), rate);
            }
            for alias in aliases.split(';').filter(|s| !s.is_empty()) {
                if !identifier(alias)
                    || result
                        .aliases
                        .insert(alias.to_owned(), kind.clone())
                        .is_some()
                {
                    return Err(format!("invalid or duplicate alias: {alias}"));
                }
            }
            result.quantities.push(Quantity {
                kind,
                label,
                dimension,
                unit,
            });
        }
        for alias in result.aliases.keys() {
            if kinds.contains(alias) {
                return Err(format!("alias shadows quantity: {alias}"));
            }
        }
        result.rates.insert("Number".into(), "InverseTime".into());
        for rate in result.rates.values() {
            if !kinds.contains(rate) {
                return Err(format!("unknown derivative kind: {rate}"));
            }
        }
        for [relation, a, b, c] in records::<4>(relationships)? {
            for name in [&a, &b, &c].into_iter().filter(|s| !s.is_empty()) {
                if !kinds.contains(name) {
                    return Err(format!("unknown quantity {name} in {relation}"));
                }
            }
            let unary = matches!(
                relation.as_str(),
                "reciprocal"
                    | "reciprocal_pair"
                    | "square_relationship"
                    | "thermodynamic_product"
                    | "thermodynamic_scale"
            );
            if a.is_empty() || b.is_empty() || (unary != c.is_empty()) {
                return Err(format!("wrong operands for {relation}: {a},{b},{c}"));
            }
            if [&a, &b, &c].iter().any(|s| s.as_str() == "Temperature") {
                return Err("use thermodynamic_product for absolute temperature".into());
            }
            if a == "Number" || b == "Number" {
                return Err("Number operand relationships are implicit; use reciprocal declarations for inverse kinds".into());
            }
            let ops = &mut result.operations;
            match relation.as_str() {
                "product" | "directional_product" => {
                    add(ops, &a, "Mul", &b, &c)?;
                    add(ops, &b, "Mul", &a, &c)?;
                    if relation == "product" {
                        add(ops, &c, "Div", &a, &b)?;
                        add(ops, &c, "Div", &b, &a)?;
                    }
                }
                "thermodynamic_product" | "thermodynamic_scale" => {
                    add(ops, &a, "Mul", "Temperature", &b)?;
                    add(ops, "Temperature", "Mul", &a, &b)?;
                    if relation == "thermodynamic_product" {
                        add(ops, &b, "Div", "Temperature", &a)?;
                    }
                }
                "square_relationship" => {
                    add(ops, &a, "Mul", &a, &b)?;
                    add(ops, &b, "Div", &a, &a)?;
                    if result.roots.insert(b.clone(), a.clone()).is_some() {
                        return Err(format!("duplicate root: {b}"));
                    }
                }
                "reciprocal" | "reciprocal_pair" => {
                    add(ops, "Number", "Div", &a, &b)?;
                    if relation == "reciprocal_pair" {
                        add(ops, "Number", "Div", &b, &a)?;
                        add(ops, &a, "Mul", &b, "Number")?;
                        add(ops, &b, "Mul", &a, "Number")?;
                    }
                }
                "mul" => add(ops, &a, "Mul", &b, &c)?,
                "div" => add(ops, &a, "Div", &b, &c)?,
                "dot" | "dot_pair" | "cross" | "cross_pair" => {
                    let op = if relation.starts_with("dot") {
                        "DotProduct"
                    } else {
                        "CrossProduct"
                    };
                    add(&mut result.geometry, &a, op, &b, &c)?;
                    if relation.ends_with("_pair") {
                        add(&mut result.geometry, &b, op, &a, &c)?;
                    }
                }
                _ => return Err(format!("unknown relationship: {relation}")),
            }
        }
        Ok(result)
    }

    pub fn kinds(&self) -> BTreeSet<String> {
        self.quantities.iter().map(|q| q.kind.clone()).collect()
    }

    pub fn value_operations(&self) -> Operations {
        let kinds = self.kinds();
        let mut operations = self.operations.clone();
        for kind in &kinds {
            if kind != "Ratio" {
                operations.insert((kind.clone(), "Mul", "Ratio".into(), kind.clone()));
                operations.insert((kind.clone(), "Div", "Ratio".into(), kind.clone()));
                operations.insert(("Ratio".into(), "Mul", kind.clone(), kind.clone()));
            }
            operations.insert(("Number".into(), "Mul", kind.clone(), kind.clone()));
        }
        operations.insert((
            "TemperatureDifference".into(),
            "Add",
            "Temperature".into(),
            "Temperature".into(),
        ));
        operations
    }

    pub fn unit_operations(&self, operations: &Operations) -> Operations {
        let kinds = self.kinds();
        let mut unit_operations = operations.clone();
        for kind in &kinds {
            unit_operations.insert((kind.clone(), "Mul", "Number".into(), kind.clone()));
            unit_operations.insert((kind.clone(), "Div", kind.clone(), "Number".into()));
        }
        unit_operations.retain(|(a, _, b, _)| a != "Temperature" && b != "Temperature");
        unit_operations
    }

    /// Runtime block assembly needs the same nominal products as typed arithmetic.
    pub fn physical_kinds(&self, operations: &Operations) -> String {
        let mut out = String::from(
            r#"/// The physical kind of a linear scalar, independent of precision and complex storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PhysicalKind {
    /// Dimensionless scalar kind.
    Number,
"#,
        );
        for quantity in &self.quantities {
            writeln!(
                out,
                "    /// Physical kind for {} (`{}`).\n    {},",
                quantity.label, quantity.unit, quantity.kind
            )
            .unwrap();
        }

        out.push_str(
            r#"}

impl PhysicalKind {
    /// Registered scalar multiplication. Equal dimensions alone do not define a product.
    pub fn product(self, rhs: Self) -> Option<Self> {
        use PhysicalKind::*;
        match (self, rhs) {
            (Number, Number) => Some(Number),
"#,
        );
        for (lhs, op, rhs, output) in operations {
            if *op == "Mul" {
                writeln!(out, "            ({lhs}, {rhs}) => Some({output}),").unwrap();
            }
        }
        out.push_str(
            "            _ => None,
        }
    }
}
",
        );
        out
    }

    /// Emit nominal kind markers, kind-algebra trait impls, precision type aliases,
    /// and companion macros in one file.
    pub fn kinds_module<'a>(
        &'a self,
        wire_meta: impl Fn(&'a Quantity) -> (&'a str, bool, &'a str),
    ) -> String {
        let mut out = String::from(
            "/// Nominal physical quantity kind markers used as the first type parameter of [`crate::Quantity`].\npub mod kinds {\n    /// Marker for a dimensionless scalar result (`Number<R>`).\n    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]\n    pub struct Number;\n\n",
        );

        for q in &self.quantities {
            writeln!(
                out,
                "    /// Nominal kind marker for {} (`{}`).\n    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]\n    pub struct {};",
                q.label, q.unit, q.kind
            )
            .unwrap();
        }
        for (alias, kind) in &self.aliases {
            writeln!(
                out,
                "    /// Alias for [`{kind}`].\n    pub type {alias} = {kind};"
            )
            .unwrap();
        }
        out.push_str("}\n\n");

        for q in &self.quantities {
            let (wire_base, wire_prefixable, display_symbol) = wire_meta(q);
            writeln!(
                out,
                "impl crate::quantity::sealed_kind::Sealed for kinds::{kind} {{}}
impl crate::LinearKind for kinds::{kind} {{
    const NAME: &'static str = {kind:?};
    const LABEL: &'static str = {label:?};
    const SI_UNIT: &'static str = {si_unit:?};
    const DISPLAY_SYMBOL: &'static str = {display_symbol:?};
    const WIRE_BASE_UNIT: &'static str = {wire_base:?};
    const WIRE_PREFIXABLE: bool = {wire_prefixable};
    const DIMENSION: crate::dimension::Dimension = crate::dimension::Dimension::{dim};
}}
impl crate::quantity::BuiltinLinearKind for kinds::{kind} {{
    const KIND: crate::PhysicalKind = crate::PhysicalKind::{kind};
}}",
                kind = q.kind,
                label = q.label,
                si_unit = q.unit,
                display_symbol = display_symbol,
                wire_base = wire_base,
                wire_prefixable = wire_prefixable,
                dim = q.dimension,
            )
            .unwrap();
        }

        // Ratio left-multiplication and right-division (right-multiplication for all K
        // including Ratio * Ratio -> Ratio is covered by a single blanket impl).
        for q in &self.quantities {
            if q.kind != "Ratio" {
                writeln!(
                    out,
                    "impl crate::quantity::MulKind<kinds::{k}> for kinds::Ratio {{ type Output = kinds::{k}; }}
impl crate::quantity::DivKind<kinds::Ratio> for kinds::{k} {{ type Output = kinds::{k}; }}",
                    k = q.kind,
                )
                .unwrap();
            }
        }

        // Registered binary, reciprocal, and thermodynamic relationships.
        for (a, op, b, c) in &self.operations {
            if a == "Ratio" && *op == "Mul" && b == "Ratio" && c == "Ratio" {
                continue;
            }
            if a == "Number" {
                writeln!(
                    out,
                    "impl crate::quantity::ReciprocalKind for kinds::{b} {{ type Output = kinds::{c}; }}"
                )
                .unwrap();
            } else if a == "Temperature" {
                writeln!(
                    out,
                    "impl crate::quantity::ThermodynamicMulKind for kinds::{b} {{ type Output = kinds::{c}; }}"
                )
                .unwrap();
            } else if b == "Temperature" {
                if *op == "Div" {
                    writeln!(
                        out,
                        "impl crate::quantity::ThermodynamicDivKind for kinds::{a} {{ type Output = kinds::{c}; }}"
                    )
                    .unwrap();
                }
            } else if *op == "Mul" {
                writeln!(
                    out,
                    "impl crate::quantity::MulKind<kinds::{b}> for kinds::{a} {{ type Output = kinds::{c}; }}"
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "impl crate::quantity::DivKind<kinds::{b}> for kinds::{a} {{ type Output = kinds::{c}; }}"
                )
                .unwrap();
            }
        }

        for (squared, root) in &self.roots {
            writeln!(
                out,
                "impl crate::quantity::SqrtKind for kinds::{squared} {{ type Output = kinds::{root}; }}"
            )
            .unwrap();
        }

        #[cfg(feature = "linear")]
        for (a, op, b, c) in &self.geometry {
            let trait_name = if *op == "DotProduct" {
                "DotKind"
            } else {
                "CrossKind"
            };
            writeln!(
                out,
                "impl crate::quantity::{trait_name}<kinds::{b}> for kinds::{a} {{ type Output = kinds::{c}; }}"
            )
            .unwrap();
        }

        out.push_str("\nmacro_rules! registered_quantities { ($scalar:ty) => {\n");
        for Quantity {
            kind, label, unit, ..
        } in &self.quantities
        {
            writeln!(
                out,
                "    #[doc = concat!(\"A \", {label:?}, \", stored in SI units (\", {unit:?}, \").\")]\n    pub type {kind} = crate::Quantity<crate::kinds::{kind}, $scalar>;"
            )
            .unwrap();
        }
        for (alias, kind) in &self.aliases {
            writeln!(
                out,
                "    /// Alias for [`{kind}`].\n    pub type {alias} = {kind};"
            )
            .unwrap();
        }
        out.push_str("}; }\npub(crate) use registered_quantities;\n");

        // Companions implement local traits for the same nominal kinds and
        // products as core, even if a consumer renames the units dependency.
        out.push_str("#[doc(hidden)]\n#[macro_export]\nmacro_rules! __thaum_linear_kinds { ($p:ident, $callback:ident) => {\n");
        for Quantity { kind, .. } in &self.quantities {
            writeln!(out, "$callback!($crate::$p::{kind}, $p);").unwrap();
        }
        out.push_str("}; }\n");
        out.push_str("#[doc(hidden)]\n#[macro_export]\nmacro_rules! __thaum_products { ($p:ident, $callback:ident) => {\n");
        for (a, op, b, _) in &self.operations {
            if *op == "Mul" && a != "Number" {
                writeln!(out, "$callback!($crate::$p::{a}, $crate::$p::{b});").unwrap();
            }
        }
        out.push_str("}; }\n");
        // A downstream crate can implement its own endpoint traits without
        // copying the quantity registry or interpreting dimensions as kinds.
        out.push_str(
            r#"#[cfg(feature = "exact")]
#[doc(hidden)]
#[macro_export]
macro_rules! __thaum_exact_kinds { ($value:ident, $root:ident) => {
"#,
        );
        for precision in ["f32", "f64"] {
            for Quantity {
                kind, label, unit, ..
            } in &self.quantities
            {
                writeln!(
                    out,
                    "$value!($crate::{precision}::{kind}, {precision}, {unit:?}, {label:?});"
                )
                .unwrap();
            }
            for (squared, root) in &self.roots {
                writeln!(
                    out,
                    "$root!($crate::{precision}::{squared}, $crate::{precision}::{root});"
                )
                .unwrap();
            }
        }
        out.push_str("}; }\n");
        out
    }
}
