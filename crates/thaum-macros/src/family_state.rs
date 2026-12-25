use proc_macro2::TokenStream as Tokens;
use quote::{format_ident, quote};
use syn::ext::IdentExt;
use syn::parse::{Parse, ParseStream};
use syn::{Attribute, Error, FieldsNamed, Ident, Path, Result, Token, Visibility, parenthesized};

use crate::family_space::{family_debug_eq, filter_derives, ordinary_record, record};
use crate::fields::RecordFields;

pub(crate) struct StateDeclaration {
    thaum: Path,
    attrs: Vec<Attribute>,
    vis: Visibility,
    name: Ident,
    increment: Ident,
    rate: Ident,
    fields: FieldsNamed,
}

impl Parse for StateDeclaration {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let thaum = input.parse()?;
        input.parse::<Token![;]>()?;
        let attrs = input.call(Attribute::parse_outer)?;
        let vis = input.parse()?;
        input.parse::<Token![struct]>()?;
        let name: Ident = input.parse()?;

        let (increment, rate) = if input.peek(Token![=>]) {
            input.parse::<Token![=>]>()?;
            if input.peek(syn::token::Paren) {
                let content;
                parenthesized!(content in input);
                let inc: Ident = content.parse()?;
                content.parse::<Token![,]>()?;
                let rate: Ident = content.parse()?;
                let _ = content.parse::<Option<Token![,]>>()?;
                if !content.is_empty() {
                    return Err(content.error("expected `(IncrementName, RateName)`"));
                }
                (inc, rate)
            } else {
                let first: Ident = input.parse()?;
                if input.peek(Token![,]) {
                    input.parse::<Token![,]>()?;
                    let second: Ident = input.parse()?;
                    (first, second)
                } else {
                    (format_ident!("{name}Increment"), first)
                }
            }
        } else {
            (
                format_ident!("{name}Increment"),
                format_ident!("{name}Rate"),
            )
        };

        let fields: FieldsNamed = input.parse()?;
        if fields.named.is_empty() {
            return Err(Error::new_spanned(
                name,
                "state_space requires at least one field",
            ));
        }

        if increment.unraw() == name.unraw()
            || rate.unraw() == name.unraw()
            || increment.unraw() == rate.unraw()
        {
            return Err(Error::new_spanned(
                name,
                "state, increment and rate must have distinct names",
            ));
        }

        for attr in attrs
            .iter()
            .chain(fields.named.iter().flat_map(|f| &f.attrs))
        {
            if attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr") {
                return Err(Error::new_spanned(
                    attr,
                    "apply conditional attributes to the whole state_space! invocation",
                ));
            }
        }

        Ok(Self {
            thaum,
            attrs,
            vis,
            name,
            increment,
            rate,
            fields,
        })
    }
}

pub(crate) fn expand(input: StateDeclaration) -> Result<Tokens> {
    let StateDeclaration {
        thaum,
        attrs,
        vis,
        name,
        increment,
        rate,
        fields,
    } = input;

    let names: Vec<_> = fields
        .named
        .iter()
        .map(|f| f.ident.clone().unwrap())
        .collect();
    let visibility: Vec<_> = fields.named.iter().map(|f| f.vis.clone()).collect();
    let sources: Vec<_> = fields.named.iter().map(|f| &f.ty).collect();

    let mut has_local_fields = false;
    let mut charts = Vec::with_capacity(fields.named.len());
    let mut stripped_attrs: Vec<Vec<Attribute>> = Vec::with_capacity(fields.named.len());

    for field in &fields.named {
        let chart = update_frame(field, &thaum)?;
        has_local_fields |= chart.is_some();
        charts.push(chart.unwrap_or_else(|| quote!(#thaum::state::Linear)));

        let kept: Vec<Attribute> = field
            .attrs
            .iter()
            .filter(|attr| !attr.path().is_ident("state_space"))
            .cloned()
            .collect();
        stripped_attrs.push(kept);
    }

    let field_attrs: Vec<&[Attribute]> = stripped_attrs.iter().map(Vec::as_slice).collect();
    let first = sources[0];
    let default = quote!(<#first as #thaum::family::OrdinaryFamily>::Family);

    let state_types: Vec<_> = sources
        .iter()
        .map(|ty| quote!(<#ty as #thaum::family::FamilyConstant<Q>>::Output))
        .collect();
    let inc_types: Vec<_> = sources
        .iter()
        .zip(&charts)
        .map(|(ty, chart)| {
            quote!(<<#ty as #thaum::StateSpace<#chart>>::Increment as #thaum::family::FamilyConstant<Q>>::Output)
        })
        .collect();
    let rate_types: Vec<_> = inc_types
        .iter()
        .map(|ty| quote!(<#ty as #thaum::TimeDerivative>::Rate))
        .collect();

    let filtered_attrs = filter_derives(&attrs);
    let mut result = quote! {
        const _: fn() = || {
            fn same_family<A: #thaum::family::OrdinaryFamily, B: #thaum::family::OrdinaryFamily<Family = A::Family>>() {}
            #(same_family::<#first, #sources>();)*
        };

        #(#filtered_attrs)*
        #vis struct #name<Q: #thaum::QuantityFamily = #default> {
            #(#(#field_attrs)* #visibility #names: #state_types,)*
        }
        impl<Q: #thaum::QuantityFamily> ::core::marker::Copy for #name<Q> {}
        impl<Q: #thaum::QuantityFamily> ::core::clone::Clone for #name<Q> {
            fn clone(&self) -> Self { *self }
        }
        impl<Q: #thaum::QuantityFamily> #thaum::TimeDerivative for #name<Q> {
            type Rate = #rate<Q>;
            type Time = Q::Time;
        }
    };

    // Increment<Q> and Rate<Q> records
    result.extend(record(
        &increment,
        &[],
        &field_attrs,
        &vis,
        &default,
        RecordFields {
            names: &names,
            visibility: &visibility,
            types: &inc_types,
        },
        &thaum,
    ));
    result.extend(quote! {
        impl<Q: #thaum::QuantityFamily> #thaum::TimeDerivative for #increment<Q> {
            type Rate = #rate<Q>;
            type Time = Q::Time;
        }
    });

    result.extend(record(
        &rate,
        &[],
        &field_attrs,
        &vis,
        &default,
        RecordFields {
            names: &names,
            visibility: &visibility,
            types: &rate_types,
        },
        &thaum,
    ));
    result.extend(quote! {
        impl<Q: #thaum::QuantityFamily> #thaum::TimeDerivative for #rate<Q> {
            type Rate = #thaum::differentiation::PerSecond<Self>;
            type Time = Q::Time;
        }
    });

    let value_names: Vec<_> = names
        .iter()
        .map(|n| format_ident!("__value_{}", n))
        .collect();
    let tangent_names: Vec<_> = names
        .iter()
        .map(|n| format_ident!("__tangent_{}", n))
        .collect();

    for precision in ["f32", "f64"] {
        let precision = format_ident!("{precision}");
        let values = quote!(#thaum::family::#precision::Values);
        let perturbations = quote!(#thaum::family::#precision::Perturbations);

        if has_local_fields {
            result.extend(family_debug(&name, &names, &values));

            let perturbations_debug = family_debug(&name, &names, &perturbations);
            result.extend(quote! {
                #thaum::__if_autodiff! {
                    #perturbations_debug
                }
            });
        } else {
            result.extend(family_debug_eq(&name, &names, &values));

            let perturbations_debug_eq = family_debug_eq(&name, &names, &perturbations);
            result.extend(quote! {
                #thaum::__if_autodiff! {
                    #perturbations_debug_eq
                }
            });
        }

        let concrete_state_types: Vec<_> = sources
            .iter()
            .map(|ty| quote!(<#ty as #thaum::family::FamilyConstant<#values>>::Output))
            .collect();
        let concrete_inc_types: Vec<_> = sources
            .iter()
            .zip(&charts)
            .map(|(ty, chart)| {
                quote!(<<#ty as #thaum::StateSpace<#chart>>::Increment as #thaum::family::FamilyConstant<#values>>::Output)
            })
            .collect();
        let concrete_rate_types: Vec<_> = concrete_inc_types
            .iter()
            .map(|ty| quote!(<#ty as #thaum::TimeDerivative>::Rate))
            .collect();

        // Increment ordinary space + scalar multiplication
        result.extend(ordinary_record(
            &increment,
            RecordFields {
                names: &names,
                visibility: &visibility,
                types: &concrete_inc_types,
            },
            &values,
            &perturbations,
            true,
            &thaum,
        ));
        result.extend(quote! {
            impl ::core::ops::Mul<#increment<#values>> for ::core::primitive::#precision {
                type Output = #increment<#values>;
                fn mul(self, rhs: #increment<#values>) -> Self::Output {
                    rhs * self
                }
            }
        });

        // Rate ordinary space + RateSpace + scalar/time multiplication
        result.extend(ordinary_record(
            &rate,
            RecordFields {
                names: &names,
                visibility: &visibility,
                types: &concrete_rate_types,
            },
            &values,
            &perturbations,
            false,
            &thaum,
        ));
        result.extend(quote! {
            impl #thaum::RateSpace for #rate<#values> {
                type State = #increment<#values>;
                type Time = #thaum::#precision::Time;

                fn scaled(self, factor: ::core::primitive::#precision) -> Self {
                    let mut values = #thaum::QuantitySpace::into_coordinates(self);
                    for value in values.as_mut() { *value *= factor; }
                    <Self as #thaum::QuantitySpace>::from_coordinates(values)
                }
                fn integrated(self, dt: Self::Time) -> Self::State {
                    #increment { #(#names: self.#names * dt,)* }
                }
            }
            impl<__Factor: #thaum::RateFactor<Self>> ::core::ops::Mul<__Factor> for #rate<#values> {
                type Output = <__Factor as #thaum::RateFactor<Self>>::Output;
                fn mul(self, factor: __Factor) -> Self::Output {
                    #thaum::RateFactor::apply(factor, self)
                }
            }
            impl ::core::ops::Mul<#rate<#values>> for ::core::primitive::#precision {
                type Output = #rate<#values>;
                fn mul(self, rhs: #rate<#values>) -> Self::Output {
                    #thaum::RateSpace::scaled(rhs, self)
                }
            }
            impl ::core::ops::Mul<#rate<#values>> for #thaum::#precision::Time {
                type Output = #increment<#values>;
                fn mul(self, rhs: #rate<#values>) -> Self::Output {
                    #thaum::RateSpace::integrated(rhs, self)
                }
            }
        });

        // StateSpace, optional AffineState, OrdinaryFamily, FamilyConstant, and autodiff State traits on Name<Values>
        let state_spaces: Vec<_> = concrete_state_types
            .iter()
            .zip(&charts)
            .map(|(ty, chart)| quote!(<#ty as #thaum::StateSpace<#chart>>))
            .collect();
        let diff_states: Vec<_> = concrete_state_types
            .iter()
            .zip(&charts)
            .map(
                |(ty, chart)| quote!(<#ty as #thaum::differentiation::DifferentiableState<#chart>>),
            )
            .collect();
        let seeded_states: Vec<_> = sources
            .iter()
            .zip(&charts)
            .map(|(ty, chart)| {
                quote!(<<#ty as #thaum::family::FamilyConstant<#perturbations>>::Output as #thaum::differentiation::SeededState<#chart>>)
            })
            .collect();

        // Only records with a single global additive chart can be affine.
        let affine = (!has_local_fields).then(|| {
            quote! {
                impl #thaum::AffineState for #name<#values> {
                    fn displacement(self) -> #increment<#values> {
                        #increment {
                            #(#names: <#concrete_state_types as #thaum::AffineState>::displacement(self.#names),)*
                        }
                    }

                    fn try_from_origin(
                        value: #increment<#values>,
                    ) -> ::core::result::Result<Self, #thaum::StateError> {
                        ::core::result::Result::Ok(Self {
                            #(#names: <#concrete_state_types as #thaum::AffineState>::try_from_origin(value.#names)?,)*
                        })
                    }
                }
            }
        });

        result.extend(quote! {
            impl #thaum::family::OrdinaryFamily for #name<#values> {
                type Family = #values;
            }
            impl<Q: #thaum::QuantityFamily> #thaum::family::FamilyConstant<Q> for #name<#values> {
                type Output = #name<Q>;
                fn lift(self) -> Self::Output {
                    #name { #(#names: Q::constant(self.#names),)* }
                }
            }
            impl #thaum::StateSpace for #name<#values> {
                type Increment = #increment<#values>;

                fn retract(
                    self,
                    by: #increment<#values>,
                ) -> ::core::result::Result<Self, #thaum::StateError> {
                    ::core::result::Result::Ok(Self {
                        #(#names: #state_spaces::retract(self.#names, by.#names)?,)*
                    })
                }

                fn difference(
                    self,
                    base: Self,
                ) -> ::core::result::Result<#increment<#values>, #thaum::StateError> {
                    ::core::result::Result::Ok(#increment {
                        #(#names: #state_spaces::difference(self.#names, base.#names)?,)*
                    })
                }

                fn history_difference(
                    self,
                    current: Self,
                    path: #thaum::state::StepPath<#increment<#values>>,
                ) -> ::core::result::Result<#increment<#values>, #thaum::StateError> {
                    ::core::result::Result::Ok(#increment {
                        #(#names: #state_spaces::history_difference(
                            self.#names, current.#names, path.map(|step| step.#names),
                        )?,)*
                    })
                }

                fn is_finite(self) -> bool {
                    true #(&& #state_spaces::is_finite(self.#names))*
                }

                fn chart_origin(self) -> #increment<#values> {
                    #increment { #(#names: #state_spaces::chart_origin(self.#names),)* }
                }

                fn chart_state(
                    self,
                    value: #increment<#values>,
                ) -> ::core::result::Result<Self, #thaum::StateError> {
                    ::core::result::Result::Ok(Self {
                        #(#names: #state_spaces::chart_state(self.#names, value.#names)?,)*
                    })
                }

                fn rate_to_chart(
                    at: #increment<#values>,
                    rate: #rate<#values>,
                ) -> ::core::option::Option<#rate<#values>> {
                    ::core::option::Option::Some(#rate {
                        #(#names: #state_spaces::rate_to_chart(at.#names, rate.#names)?,)*
                    })
                }

                fn rate_from_chart(
                    at: #increment<#values>,
                    rate: #rate<#values>,
                ) -> ::core::option::Option<#rate<#values>> {
                    ::core::option::Option::Some(#rate {
                        #(#names: #state_spaces::rate_from_chart(at.#names, rate.#names)?,)*
                    })
                }

                fn error_reference(
                    self,
                    next: Self,
                    step: #increment<#values>,
                ) -> #increment<#values> {
                    #increment {
                        #(#names: #state_spaces::error_reference(self.#names, next.#names, step.#names),)*
                    }
                }
            }
            #affine
            #thaum::__if_autodiff! {
                impl #thaum::differentiation::DifferentiableState for #name<#values> {
                    type Seeded = #name<#perturbations>;
                    fn seed_state(self, direction: #increment<#values>) -> Self::Seeded {
                        #name { #(#names: #diff_states::seed_state(self.#names, direction.#names),)* }
                    }
                }
                impl #thaum::differentiation::SeededState for #name<#perturbations> {
                    type Values = #name<#values>;
                    fn split_state(self) -> (Self::Values, #increment<#values>) {
                        #(let (#value_names, #tangent_names) = #seeded_states::split_state(self.#names);)*
                        (#name { #(#names: #value_names,)* }, #increment { #(#names: #tangent_names,)* })
                    }
                }
            }
        });
    }

    Ok(result)
}

fn family_debug(name: &Ident, names: &[Ident], family: &Tokens) -> Tokens {
    let name_str = name.to_string();

    quote! {
        impl ::core::fmt::Debug for #name<#family> {
            fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                f.debug_struct(#name_str)
                    #(.field(stringify!(#names), &self.#names))*
                    .finish()
            }
        }
    }
}

fn update_frame(field: &syn::Field, thaum: &Path) -> Result<Option<Tokens>> {
    let mut attributes = field
        .attrs
        .iter()
        .filter(|a| a.path().is_ident("state_space"));

    let Some(attr) = attributes.next() else {
        return Ok(None);
    };

    if let Some(duplicate) = attributes.next() {
        return Err(Error::new_spanned(
            duplicate,
            "choose only one state update convention per field",
        ));
    }

    let invalid = || Error::new_spanned(attr, "expected `body`, `world` or `local`");
    let convention = attr.parse_args::<Ident>().map_err(|_| invalid())?;
    let chart = match convention.to_string().as_str() {
        "body" => quote!(#thaum::state::BodyUpdate),
        "world" => quote!(#thaum::state::WorldUpdate),
        // A nested record specifies its own update frames.
        "local" => quote!(#thaum::state::Linear),
        _ => return Err(invalid()),
    };

    Ok(Some(chart))
}

#[cfg(test)]
mod tests {
    use super::*;
    use syn::parse_quote;

    #[test]
    fn family_state_parses_and_strips_chart_attributes() {
        let expanded = expand(parse_quote! {
            ::thaum;
            struct Robot {
                /// World position.
                pub position: Point3<World>,
                /// Body attitude.
                #[state_space(body)]
                pub attitude: FrameRotation<Body, World>,
                #[state_space(world)]
                pub tool: RigidTransform3<Tool, World>,
                #[state_space(local)]
                pub nested: SubState,
            }
        })
        .unwrap();

        let text = expanded.to_string();
        assert!(text.contains("BodyUpdate"));
        assert!(text.contains("WorldUpdate"));
        assert!(!text.contains("AffineState"));

        let file: syn::File = syn::parse2(expanded).unwrap();
        let mut struct_count = 0;

        for item in file.items {
            if let syn::Item::Struct(record) = item {
                struct_count += 1;

                for field in record.fields {
                    assert!(
                        !field.attrs.iter().any(|a| a.path().is_ident("state_space")),
                        "#[state_space(...)] leaked onto generated struct {}",
                        record.ident
                    );
                }
            }
        }

        assert_eq!(struct_count, 3);
    }

    #[test]
    fn family_state_emits_affine_state_only_when_all_fields_are_linear() {
        let expanded = expand(parse_quote! {
            ::thaum;
            struct Thermal {
                temp: Temperature,
                position: Point3<World>,
            }
        })
        .unwrap();

        let text = expanded.to_string();
        assert!(text.contains("AffineState"));
    }

    #[test]
    fn family_state_rejects_invalid_and_duplicate_update_frames() {
        for option in ["body, world", "world, world", "inertial", "body = true", ""] {
            let input: StateDeclaration = syn::parse_str(&format!(
                "::thaum; struct Car {{ #[state_space({option})] pose: Rotation }}"
            ))
            .unwrap();
            let err = expand(input).unwrap_err();
            assert_eq!(err.to_string(), "expected `body`, `world` or `local`");
        }

        let dup: StateDeclaration = syn::parse_str(
            "::thaum; struct Car { #[state_space(body)] #[state_space(world)] pose: Rotation }",
        )
        .unwrap();
        let err = expand(dup).unwrap_err();
        assert_eq!(
            err.to_string(),
            "choose only one state update convention per field"
        );
    }
}
