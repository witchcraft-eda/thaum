//! Generate the model family from the same nominal kind/operation registry used
//! by ordinary quantities. Relationships are validated and expanded once.

use std::collections::BTreeSet;
use std::fmt::Write;

use super::registry::{Operations, Registry};

pub fn generate(
    registry: &Registry,
    operations: &Operations,
    unit_operations: &Operations,
) -> String {
    let mut kinds = registry.kinds();
    let aliases = &registry.aliases;
    let rates = &registry.rates;
    let roots = &registry.roots;
    kinds.insert("Number".into());
    let mut out = String::from(
        "/// Coherent value and first-order representations of every canonical linear quantity kind.\n/// Models need one bound; registered arithmetic preserves nominal kinds.\n/// `constant` keeps a captured parameter fixed. Put it in the input to differentiate it.\n#[doc(hidden)]\npub trait FamilyTypes: FamilyRepresentation + Merge<Self, Output=Self> + Merge<f32::Values, Output=Self> + Merge<f64::Values, Output=Self> + LiftFrom<Self> + LiftFrom<f32::Values> + LiftFrom<f64::Values> {\n",
    );
    for kind in &kinds {
        write!(
            out,
            "type {kind}: FamilyValue<Self::Number> + differentiation::RateRepresentation + FamilyScalar<Family=Self, Kind=kinds::{kind}>"
        )
        .unwrap();
        let rate = rates
            .get(kind)
            .map(|r| format!("Self::{r}"))
            .unwrap_or_else(|| format!("differentiation::PerSecond<Self::{kind}>"));
        write!(
            out,
            " + crate::TimeDerivative<Rate = {rate}, Time = Self::Time>"
        )
        .unwrap();
        for (a, op, b, c) in operations {
            if a == kind {
                write!(out, "\n    + core::ops::{op}<Self::{b}, Output=Self::{c}>").unwrap();
            }
        }
        unit_bounds(&mut out, kind, unit_operations);
        if kind == "Angle" {
            out.push_str("\n    + differentiation::Trig<Output=Self::Number>");
        }
        if kind == "Number" {
            out.push_str("\n    + crate::One + differentiation::RealFunctions");
        }
        if kind == "Ratio" {
            out.push_str("\n    + crate::One");
        }
        if let Some(root) = roots.get(kind) {
            write!(
                out,
                "\n    + differentiation::SquareRoot<Output=Self::{root}>"
            )
            .unwrap();
        }
        out.push_str(";\n\n");
    }
    out.push_str("type Direction: FamilyScalar<Family=Self, Kind=kinds::Direction>;\n");
    for alias in aliases.keys() {
        writeln!(out, "type {alias}: Copy;").unwrap();
    }
    out.push_str(
        "type Temperature: ConstantRepresentation + PartialOrd
            + core::ops::Sub<Output = Self::TemperatureDifference>
            + core::ops::Add<Self::TemperatureDifference, Output = Self::Temperature>
            + core::ops::Sub<Self::TemperatureDifference, Output = Self::Temperature>
            + core::ops::Mul<Self::Number, Output = Self::Temperature>
            + differentiation::AbsoluteTemperature<FourthPower = Self::TemperatureFourthPower>",
    );
    for (a, op, b, c) in operations {
        if a == "Temperature" {
            write!(out, "\n    + core::ops::{op}<Self::{b},Output=Self::{c}>").unwrap();
        }
    }
    out.push_str(";\n\n");
    out.push_str("}\n\n");
    out.push_str(
        "/// A coherent quantity representation, including dimensionless arithmetic.\npub trait QuantityFamily: FamilyTypes<Number = crate::Number<<Self as FamilyRepresentation>::Representation>, Number: FamilyScalar<Family=Self, Kind=kinds::Number> + FamilyValue<Self::Number> + crate::One + differentiation::RealFunctions + differentiation::RateRepresentation",
    );
    for op in ["Add", "Sub", "Mul", "Div"] {
        write!(out, " + core::ops::{op}<f64, Output=Self::Number>").unwrap();
    }
    out.push_str(
        " + PartialOrd<f64> + crate::TimeDerivative<Rate=Self::InverseTime, Time=Self::Time>",
    );
    // Repeat number bounds at the equality: otherwise normalization to Number<R>
    // hides the inherited associated-type bounds from generic callers.
    for (a, op, b, c) in operations {
        if a == "Number" {
            write!(out, " + core::ops::{op}<Self::{b}, Output=Self::{c}>").unwrap();
        }
    }
    unit_bounds(&mut out, "Number", unit_operations);
    for (alias, kind) in aliases {
        write!(out, ", {alias}=<Self as FamilyTypes>::{kind}").unwrap();
    }
    out.push_str(
        "> {\n/// Lift a fixed physical constant into this quantity family.\nfn constant<V: FamilyConstant<Self>>(value: V) -> V::Output
    where Self: Sized {
        value.lift()
    }
}
",
    );
    out.push_str("#[doc(hidden)] pub mod kinds {\n");
    for kind in kinds.iter().map(String::as_str).chain(["Direction"]) {
        writeln!(out, "#[derive(Debug)] pub struct {kind};\nimpl super::QuantityKind for {kind} {{ type Value<Q: super::FamilyTypes> = Q::{kind}; }}").unwrap();
    }
    out.push_str("}\n");
    for precision in ["f32", "f64"] {
        write!(
            out,
            "/// `{precision}` quantity families for ordinary values and perturbations.\npub mod {precision} {{\nuse super::*;\n"
        )
        .unwrap();
        for family in ["Values", "Perturbations"] {
            if family == "Perturbations" && !cfg!(feature = "autodiff") {
                continue;
            }
            let family_doc = if family == "Values" {
                format!("Ordinary `{precision}` quantity family.")
            } else {
                format!("First-order `{precision}` dual perturbation family.")
            };
            writeln!(
                out,
                "/// {family_doc}\n#[derive(Clone, Copy, Debug, PartialEq, Eq)] pub struct {family};"
            )
            .unwrap();
            let repr = if family == "Values" {
                precision.to_owned()
            } else {
                format!("Dual<{precision},{precision}>")
            };
            writeln!(out, "impl FamilyRepresentation for {family} {{ type Representation={repr}; }}\nimpl FamilyTypes for {family} {{ type Direction={repr};").unwrap();
            for kind in &kinds {
                let ty = if kind == "Number" {
                    precision.into()
                } else {
                    format!("crate::{precision}::{kind}")
                };
                if kind == "Number" {
                    let repr = if family == "Values" {
                        ty
                    } else {
                        format!("Dual<{ty}, {ty}>")
                    };
                    writeln!(out, "type Number = crate::Number<{repr}>;").unwrap();
                } else if family == "Values" {
                    writeln!(out, "type {kind} = {ty};").unwrap();
                } else {
                    writeln!(out, "type {kind} = Dual<{ty}, {ty}>;").unwrap();
                }
            }
            for (alias, kind) in aliases {
                writeln!(out, "type {alias}=Self::{kind};").unwrap();
            }
            if family == "Values" {
                writeln!(out, "type Temperature = crate::{precision}::Temperature;").unwrap();
            } else {
                writeln!(out, "type Temperature = Dual<crate::{precision}::Temperature, crate::{precision}::TemperatureDifference>;").unwrap();
            }
            out.push_str("}\n");
            writeln!(out, "impl QuantityFamily for {family} {{}}").unwrap();
        }
        out.push_str("}\n");
        for kind in &kinds {
            let ty = format!("crate::{precision}::{kind}");
            writeln!(
                out,
                "impl FamilyScalar for {ty} {{
                type Family={precision}::Values; type Kind=kinds::{kind};
                fn into_representation(self)->{precision} {{ self.into_si() }}
                fn from_representation(value:{precision})->Self {{ Self::from_si(value) }}
            }}"
            )
            .unwrap();
            writeln!(
                out,
                "impl<Q: QuantityFamily> FamilyConstant<Q> for {ty} {{
    type Output = Q::{kind};

    fn lift(self) -> Self::Output {{
        Q::{kind}::constant_from_si(self.into_si().to_f64())
    }}
}}
"
            )
            .unwrap();
            let rate = match rates.get(kind) {
                Some(name) => format!("crate::{precision}::{name}"),
                None => format!("differentiation::PerSecond<{ty}>"),
            };
            writeln!(
                out,
                "impl crate::TimeDerivative for {ty} {{
    type Rate = {rate};
    type Time = crate::{precision}::Time;
}}
"
            )
            .unwrap();
            writeln!(
                out,
                "impl OrdinaryFamily for {ty} {{ type Family={precision}::Values; }}"
            )
            .unwrap();
            if cfg!(feature = "autodiff") {
                let (dual_ty, split, build) = if kind == "Number" {
                    (
                        format!("crate::Number<Dual<{precision},{precision}>>"),
                        "self.into_inner()".to_owned(),
                        "crate::Number::from_inner(value)".to_owned(),
                    )
                } else {
                    (
                        format!("Dual<{ty},{ty}>"),
                        "Dual::new(self.value.into_si(),self.tangent.into_si())".to_owned(),
                        format!(
                            "Dual::new({ty}::from_si(value.value),{ty}::from_si(value.tangent))"
                        ),
                    )
                };
                writeln!(
                    out,
                    "impl FamilyScalar for {dual_ty} {{
                type Family={precision}::Perturbations; type Kind=kinds::{kind};
                fn into_representation(self)->Dual<{precision},{precision}> {{ {split} }}
                fn from_representation(value:Dual<{precision},{precision}>)->Self {{ {build} }}
            }}"
                )
                .unwrap();
                let seeded_rate = match rates.get(kind) {
                    Some(name) => format!("<{}::Perturbations as FamilyTypes>::{name}", precision),
                    None => format!("differentiation::PerSecond<{dual_ty}>"),
                };
                writeln!(out, "impl crate::TimeDerivative for {dual_ty} {{ type Rate={seeded_rate}; type Time=Dual<crate::{precision}::Time, crate::{precision}::Time>; }}").unwrap();
                if kind == "Number" {
                    writeln!(out, "crate::__differentiate_scalar!({ty}, {dual_ty});").unwrap();
                }
            }
        }
        writeln!(out, "impl OrdinaryFamily for crate::{precision}::Temperature {{ type Family={precision}::Values; }}").unwrap();
        writeln!(
            out,
            "impl OrdinaryFamily for {precision} {{ type Family={precision}::Values; }}"
        )
        .unwrap();
        if cfg!(feature = "autodiff") {
            writeln!(
                out,
                "crate::__differentiate_scalar!({precision}, Dual<{precision}, {precision}>);"
            )
            .unwrap();
        }
        writeln!(out, "impl crate::TimeDerivative for {precision} {{ type Rate=crate::{precision}::InverseTime; type Time=crate::{precision}::Time; }}").unwrap();
        writeln!(
            out,
            "impl<Q: QuantityFamily> FamilyConstant<Q> for {precision} {{
    type Output = Q::Number;
    fn lift(self) -> Self::Output {{ Q::Number::constant_from_si(self.to_f64()) }}
}}"
        )
        .unwrap();
        writeln!(
            out,
            "impl<Q: QuantityFamily> FamilyConstant<Q> for crate::{precision}::Temperature {{
    type Output = Q::Temperature;

    fn lift(self) -> Self::Output {{
        Q::Temperature::constant_from_si(self.in_unit(crate::{precision}::kelvin).to_f64())
    }}
}}
"
        )
        .unwrap();
    }
    out
}

fn unit_bounds(
    out: &mut String,
    kind: &str,
    operations: &BTreeSet<(String, &str, String, String)>,
) {
    for precision in ["f32", "f64"] {
        for (a, op, b, c) in operations {
            if a == kind && b != "Number" {
                write!(
                    out,
                    "\n    + core::ops::{op}<crate::Unit<crate::{precision}::{b}>, Output=Self::{c}>"
                )
                .unwrap();
            }
            if b == kind && a != "Number" {
                write!(
                    out,
                    "\n    + crate::Unit{op}<crate::{precision}::{a}, Output=Self::{c}>"
                )
                .unwrap();
            }
        }
    }
}
