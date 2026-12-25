use proc_macro2::TokenStream as Tokens;
use quote::{format_ident, quote};
use syn::ext::IdentExt;
use syn::parse::{Parse, ParseStream};
use syn::{Attribute, Error, FieldsNamed, Ident, Path, Result, Token, Visibility};

pub(crate) struct Declaration {
    thaum: Path,
    attrs: Vec<Attribute>,
    vis: Visibility,
    name: Ident,
    rate: Option<Ident>,
    fields: FieldsNamed,
}

impl Parse for Declaration {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let thaum = input.parse()?;
        input.parse::<Token![;]>()?;
        let attrs = input.call(Attribute::parse_outer)?;
        let vis = input.parse()?;
        input.parse::<Token![struct]>()?;
        let name: Ident = input.parse()?;
        let rate = if input.peek(Token![=>]) {
            input.parse::<Token![=>]>()?;
            Some(input.parse::<Ident>()?)
        } else {
            None
        };
        let fields: FieldsNamed = input.parse()?;
        if fields.named.is_empty() {
            return Err(Error::new_spanned(
                name,
                "quantity_space requires at least one field",
            ));
        }
        if rate.as_ref().is_some_and(|id| id.unraw() == name.unraw()) {
            return Err(Error::new_spanned(
                name,
                "state and rate must have different names",
            ));
        }
        // The layout, selectors and all generated impls require the same fields.
        for attr in attrs
            .iter()
            .chain(fields.named.iter().flat_map(|f| &f.attrs))
        {
            if attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr") {
                return Err(Error::new_spanned(
                    attr,
                    "apply conditional attributes to the whole quantity_space! invocation",
                ));
            }
        }
        Ok(Self {
            thaum,
            attrs,
            vis,
            name,
            rate,
            fields,
        })
    }
}

use crate::fields::RecordFields;

pub(crate) fn expand(input: Declaration) -> Result<Tokens> {
    let Declaration {
        thaum,
        attrs,
        vis,
        name,
        rate,
        fields,
    } = input;
    let names: Vec<_> = fields
        .named
        .iter()
        .map(|f| f.ident.clone().unwrap())
        .collect();
    let visibility: Vec<_> = fields.named.iter().map(|f| f.vis.clone()).collect();
    let field_attrs: Vec<_> = fields.named.iter().map(|f| f.attrs.as_slice()).collect();
    let sources: Vec<_> = fields.named.iter().map(|f| &f.ty).collect();
    let first = sources[0];
    let default = quote!(<#first as #thaum::family::OrdinaryFamily>::Family);
    let value_types: Vec<_> = sources
        .iter()
        .map(|ty| quote!(<#ty as #thaum::family::FamilyConstant<Q>>::Output))
        .collect();
    let rate_types: Vec<_> = value_types
        .iter()
        .map(|ty| quote!(<#ty as #thaum::TimeDerivative>::Rate))
        .collect();
    let mut result = quote! {
        // Imported field types must agree before an explicit family override.
        const _: fn() = || {
            fn same_family<A: #thaum::family::OrdinaryFamily, B: #thaum::family::OrdinaryFamily<Family = A::Family>>() {}
            #(same_family::<#first, #sources>();)*
        };
    };

    result.extend(record(
        &name,
        &attrs,
        &field_attrs,
        &vis,
        &default,
        RecordFields {
            names: &names,
            visibility: &visibility,
            types: &value_types,
        },
        &thaum,
    ));
    let state_rate = rate
        .as_ref()
        .map(|r| quote!(#r<Q>))
        .unwrap_or_else(|| quote!(#thaum::differentiation::PerSecond<Self>));
    result.extend(quote! {
        impl<Q: #thaum::QuantityFamily> #thaum::TimeDerivative for #name<Q> {
            type Rate = #state_rate;
            type Time = Q::Time;
        }
    });

    if let Some(rate_name) = &rate {
        result.extend(record(
            rate_name,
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
            impl<Q: #thaum::QuantityFamily> #thaum::TimeDerivative for #rate_name<Q> {
                type Rate = #thaum::differentiation::PerSecond<Self>;
                type Time = Q::Time;
            }
        });
    }

    for precision in ["f32", "f64"] {
        let precision = format_ident!("{precision}");
        let values = quote!(#thaum::family::#precision::Values);
        let perturbations = quote!(#thaum::family::#precision::Perturbations);
        let types: Vec<_> = sources
            .iter()
            .map(|ty| quote!(<#ty as #thaum::family::FamilyConstant<#values>>::Output))
            .collect();
        result.extend(ordinary_record(
            &name,
            RecordFields {
                names: &names,
                visibility: &visibility,
                types: &types,
            },
            &values,
            &perturbations,
            true,
            &thaum,
        ));

        result.extend(quote! {
            impl ::core::ops::Mul<#name<#values>> for #precision {
                type Output = #name<#values>;

                fn mul(self, rhs: #name<#values>) -> Self::Output {
                    rhs * self
                }
            }
        });

        if let Some(rate_name) = &rate {
            let rate_types: Vec<_> = types
                .iter()
                .map(|ty| quote!(<#ty as #thaum::TimeDerivative>::Rate))
                .collect();
            result.extend(ordinary_record(
                rate_name,
                RecordFields {
                    names: &names,
                    visibility: &visibility,
                    types: &rate_types,
                },
                &values,
                &perturbations,
                false,
                &thaum,
            ));
            result.extend(quote! {
                impl #thaum::RateSpace for #rate_name<#values> {
                    type State = #name<#values>;
                    type Time = #thaum::#precision::Time;

                    fn scaled(self, factor: #precision) -> Self {
                        let mut values = #thaum::QuantitySpace::into_coordinates(self);
                        for value in values.as_mut() { *value *= factor; }
                        <Self as #thaum::QuantitySpace>::from_coordinates(values)
                    }
                    fn integrated(self, dt: Self::Time) -> Self::State {
                        #name { #(#names: self.#names * dt,)* }
                    }
                }
                impl<__Factor: #thaum::RateFactor<Self>> ::core::ops::Mul<__Factor> for #rate_name<#values> {
                    type Output = <__Factor as #thaum::RateFactor<Self>>::Output;
                    fn mul(self, factor: __Factor) -> Self::Output {
                        #thaum::RateFactor::apply(factor, self)
                    }
                }
                impl ::core::ops::Mul<#rate_name<#values>> for #precision {
                    type Output = #rate_name<#values>;
                    fn mul(self, rhs: #rate_name<#values>) -> Self::Output {
                        #thaum::RateSpace::scaled(rhs, self)
                    }
                }
                impl ::core::ops::Mul<#rate_name<#values>> for #thaum::#precision::Time {
                    type Output = #name<#values>;
                    fn mul(self, rhs: #rate_name<#values>) -> Self::Output {
                        #thaum::RateSpace::integrated(rhs, self)
                    }
                }
            });
        }
    }
    Ok(result)
}

pub(crate) fn filter_derives(attrs: &[Attribute]) -> Vec<Attribute> {
    let mut filtered = Vec::with_capacity(attrs.len());

    for attr in attrs {
        if attr.path().is_ident("derive") {
            let mut kept = Vec::new();
            let parsed = attr.parse_nested_meta(|meta| {
                let ident = meta.path.segments.last().map(|s| s.ident.to_string());
                match ident.as_deref() {
                    Some("Copy" | "Clone" | "Debug" | "PartialEq") => {}
                    _ => kept.push(meta.path),
                }
                Ok(())
            });
            if parsed.is_ok() {
                if !kept.is_empty() {
                    filtered.push(syn::parse_quote!(#[derive(#(#kept),*)]));
                }
                continue;
            }
        }
        filtered.push(attr.clone());
    }

    filtered
}

pub(crate) fn family_debug_eq(name: &Ident, names: &[Ident], family: &Tokens) -> Tokens {
    let name_str = name.to_string();
    quote! {
        impl ::core::fmt::Debug for #name<#family> {
            fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                f.debug_struct(#name_str)
                    #(.field(stringify!(#names), &self.#names))*
                    .finish()
            }
        }
        impl ::core::cmp::PartialEq for #name<#family> {
            fn eq(&self, other: &Self) -> bool {
                true #(&& self.#names == other.#names)*
            }
        }
    }
}

pub(crate) fn record(
    name: &Ident,
    attrs: &[Attribute],
    field_attrs: &[&[Attribute]],
    vis: &Visibility,
    default: &Tokens,
    fields: RecordFields<'_>,
    thaum: &Path,
) -> Tokens {
    let RecordFields {
        names,
        visibility,
        types,
    } = fields;
    let filtered_attrs = filter_derives(attrs);
    let mut result = quote! {
        #(#filtered_attrs)*
        #vis struct #name<Q: #thaum::QuantityFamily = #default> {
            #(#(#field_attrs)* #visibility #names: #types,)*
        }
        impl<Q: #thaum::QuantityFamily> Copy for #name<Q> {}
        impl<Q: #thaum::QuantityFamily> Clone for #name<Q> {
            fn clone(&self) -> Self { *self }
        }
    };
    result.extend(crate::space::accumulation_impl(
        &quote!(#name<Q>),
        &quote!(Q: #thaum::QuantityFamily),
        fields,
        thaum,
    ));
    result
}

pub(crate) fn ordinary_record(
    name: &Ident,
    fields: RecordFields<'_>,
    values: &Tokens,
    perturbations: &Tokens,
    scalar_mul: bool,
    thaum: &Path,
) -> Tokens {
    let RecordFields { names, .. } = fields;
    let concrete = quote!(#name<#values>);
    let mut result = family_debug_eq(name, names, values);
    result.extend(family_debug_eq(name, names, perturbations));
    result.extend(crate::space::space_impl(
        &concrete, fields, scalar_mul, false, true, thaum,
    ));
    let value_names: Vec<_> = names
        .iter()
        .map(|n| format_ident!("__value_{}", n))
        .collect();
    let tangent_names: Vec<_> = names
        .iter()
        .map(|n| format_ident!("__tangent_{}", n))
        .collect();
    result.extend(quote! {
        impl #thaum::family::OrdinaryFamily for #concrete {
            type Family = #values;
        }
        impl<Q: #thaum::QuantityFamily> #thaum::family::FamilyConstant<Q> for #concrete {
            type Output = #name<Q>;
            fn lift(self) -> Self::Output {
                #name { #(#names: Q::constant(self.#names),)* }
            }
        }
        #thaum::__if_autodiff! {
            impl #thaum::differentiation::DifferentiableSpace for #concrete {
                type Seeded = #name<#perturbations>;
                fn seed(self, direction: Self) -> Self::Seeded {
                    #name { #(#names: #thaum::differentiation::DifferentiableSpace::seed(self.#names, direction.#names),)* }
                }
            }
            impl #thaum::differentiation::SeededSpace for #name<#perturbations> {
                type Values = #concrete;
                fn split(self) -> (Self::Values, Self::Values) {
                    #(let (#value_names, #tangent_names) = #thaum::differentiation::SeededSpace::split(self.#names);)*
                    (#name { #(#names: #value_names,)* }, #name { #(#names: #tangent_names,)* })
                }
            }
        }
    });
    result
}
