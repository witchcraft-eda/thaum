//! Procedural macros for `thaum`. Import the derive and the two public
//! macros from `thaum` so their generated paths match the runtime crate.
//! The crate README shows a complete example using a state and its rate.
#![deny(missing_docs)]
#![forbid(unsafe_code)]

use proc_macro::TokenStream;
use syn::{DeriveInput, Error, parse_macro_input};

mod family_space;
mod family_state;
mod fields;
mod linear_map;
mod space;
mod state;

/// Derive a physical state with `NameIncrement` and `NameRate` records.
/// Mark orientations and rigid poses with `#[state_space(body)]` or
/// `#[state_space(world)]`. Use `#[state_space(local)]` for a nested record
/// whose fields already specify their conventions.
/// Override names or the dependency path with
/// `#[state_space(increment = Change, rate = Rate, crate = measure)]`.
#[proc_macro_derive(StateSpace, attributes(state_space))]
pub fn state_space(input: TokenStream) -> TokenStream {
    state::expand(parse_macro_input!(input as DeriveInput))
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

/// Derive a fixed-size space for a nonempty struct with named linear fields.
///
/// Use `#[quantity_space(rate = MotionRate)]` to generate a matching rate
/// struct. For a dependency renamed to `measure`, add
/// `#[quantity_space(crate = measure)]`. The two options can share an attribute.
#[proc_macro_derive(QuantitySpace, attributes(quantity_space))]
pub fn quantity_space(input: TokenStream) -> TokenStream {
    space::expand(parse_macro_input!(input as DeriveInput))
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

#[doc(hidden)]
#[proc_macro]
pub fn __linear_map(input: TokenStream) -> TokenStream {
    linear_map::expand(parse_macro_input!(input as linear_map::MapInput))
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

#[doc(hidden)]
#[proc_macro]
pub fn __quantity_space(input: TokenStream) -> TokenStream {
    family_space::expand(parse_macro_input!(input as family_space::Declaration))
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

#[doc(hidden)]
#[proc_macro]
pub fn __state_space(input: TokenStream) -> TokenStream {
    family_state::expand(parse_macro_input!(input as family_state::StateDeclaration))
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use syn::parse_quote;

    #[test]
    fn state_field_requires_one_known_update_frame() {
        for option in ["body, world", "world, world", "inertial", "body = true", ""] {
            let input = syn::parse_str(&format!(
                "struct Car {{ #[state_space({option})] pose: Rotation }}"
            ))
            .unwrap();
            assert!(state::expand(input).is_err(), "accepted {option:?}");
        }
    }

    #[test]
    fn derive_identifies_the_duplicate_option_across_attributes() {
        let err = space::expand(parse_quote! {
            #[quantity_space(rate = Rate)]
            #[quantity_space(crate = measure, rate = AnotherRate)]
            struct State { x: Length }
        })
        .unwrap_err();
        assert_eq!(err.to_string(), "duplicate `rate` option in quantity_space");
    }

    #[test]
    fn state_and_rate_cannot_be_different_spellings_of_one_name() {
        let err = space::expand(parse_quote! {
            #[quantity_space(rate = r#State)]
            struct State { x: Length }
        })
        .unwrap_err();
        assert!(err.to_string().contains("different names"));
        let err = syn::parse_str("::thaum; struct r#State => State { x: Length }")
            .and_then(family_space::expand)
            .unwrap_err();
        assert!(err.to_string().contains("different names"));
    }

    #[test]
    fn state_space_derive_rejects_cfg_fields_and_duplicate_names() {
        let cfg_err = state::expand(parse_quote! {
            struct BadCfg {
                #[cfg(any())]
                x: Length,
            }
        })
        .unwrap_err();
        assert!(cfg_err.to_string().contains("conditional field attributes"));

        let dup_err = state::expand(parse_quote! {
            #[state_space(rate = r#Bad)]
            struct Bad { x: Length }
        })
        .unwrap_err();
        assert!(dup_err.to_string().contains("distinct names"));
    }

    #[test]
    fn family_state_declarations_reject_cfg_and_duplicate_names() {
        let err = syn::parse_str("::thaum; struct S => (S, R) { t: Temperature }")
            .and_then(family_state::expand)
            .unwrap_err();
        assert!(err.to_string().contains("distinct names"));

        let err = syn::parse_str("::thaum; struct S { #[cfg(any())] t: Temperature }")
            .and_then(family_state::expand)
            .unwrap_err();
        assert!(err.to_string().contains("whole state_space! invocation"));
    }

    #[test]
    fn family_declarations_retain_docs_on_the_corresponding_fields() {
        let expanded = family_space::expand(parse_quote! {
            ::thaum;
            struct State => Rate {
                /// Horizontal coordinate.
                pub x: Length,
                y: Length,
            }
        })
        .unwrap();
        let file: syn::File = syn::parse2(expanded).unwrap();
        let mut records = Vec::new();
        for item in file.items {
            if let syn::Item::Struct(record) = item {
                let mut fields = record.fields.iter();
                let attrs = &fields.next().unwrap().attrs;
                assert_eq!(attrs.len(), 1);
                assert!(attrs[0].path().is_ident("doc"));
                assert!(fields.next().unwrap().attrs.is_empty());
                records.push(record.ident.to_string());
            }
        }
        assert_eq!(records, ["State", "Rate"]);
    }

    #[test]
    fn family_declarations_explain_where_to_apply_conditional_attributes() {
        for input in [
            "struct State { #[cfg(any())] x: Length, y: Length }",
            "struct State { #[cfg_attr(all(), cfg(any()))] x: Length }",
            "#[cfg(any())] struct State { x: Length }",
        ] {
            let err = syn::parse_str(&format!("::thaum; {input}"))
                .and_then(family_space::expand)
                .unwrap_err();
            assert!(err.to_string().contains("whole quantity_space! invocation"));
        }
    }

    #[test]
    fn map_errors_identify_the_invalid_operation_or_field() {
        for (input, message) in [
            (
                "State => State { x: { y: 1.0, y: 2.0 } }",
                "duplicate coefficient for `y` in row `x`",
            ),
            (
                "|s: State| State { x: s.x, x: s.y }",
                "duplicate output equation for `x`",
            ),
            ("State => State { typo: {} }", "Omit the row"),
            (
                "|s: State| State { x: s.x, #[cfg(any())] y: gain() * s.y }",
                "whole linear_map! invocation",
            ),
            (
                "|s: State| State { #[cfg_attr(all(), cfg(any()))] x: s.x }",
                "whole linear_map! invocation",
            ),
            (
                "State => State { x: { y: 1.0, r#y: 2.0 } }",
                "duplicate coefficient",
            ),
            (
                "State => State { r#x: { y: 1.0 }, x: { x: 2.0 } }",
                "duplicate output row",
            ),
            (
                "|s: State| State { x: s.x, r#x: s.y }",
                "duplicate output equation",
            ),
            ("|s: State| State { x: s.x * r#s.x }", "cannot multiply"),
            ("|r#s: State| State { x: r#s.x / s.y }", "divisor"),
            ("|s: State| State { x: s.x * s.y }", "cannot multiply"),
            ("|s: State| State { x: s.x / s.y }", "divisor"),
            ("|s: State| State { x: s.x + 1.0 }", "constant forcing"),
        ] {
            let map = syn::parse_str(&format!("::thaum; {input}")).unwrap();
            let err = linear_map::expand(map).unwrap_err();
            assert!(err.to_string().contains(message), "{input} produced {err}");
        }
    }
}
