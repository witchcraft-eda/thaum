use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::ext::IdentExt;
use syn::{Data, DeriveInput, Error, Fields, Ident, Path, Result};

pub(crate) fn expand(input: DeriveInput) -> Result<TokenStream> {
    let name = &input.ident;
    let vis = &input.vis;
    let mut increment: Option<Ident> = None;
    let mut rate: Option<Ident> = None;
    let mut runtime: Option<Path> = None;

    for attr in input
        .attrs
        .iter()
        .filter(|a| a.path().is_ident("state_space"))
    {
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("crate") && runtime.is_none() {
                runtime = Some(meta.value()?.parse()?);
            } else if meta.path.is_ident("rate") && rate.is_none() {
                rate = Some(meta.value()?.parse()?);
            } else if meta.path.is_ident("increment") && increment.is_none() {
                increment = Some(meta.value()?.parse()?);
            } else {
                return Err(meta.error("expected a single `increment`, `rate` or `crate` option"));
            }
            Ok(())
        })?;
    }

    let thaum = runtime.unwrap_or_else(|| syn::parse_quote!(::thaum));
    let delta = increment.unwrap_or_else(|| format_ident!("{name}Increment"));
    let rate = rate.unwrap_or_else(|| format_ident!("{name}Rate"));

    let Data::Struct(data) = input.data else {
        return Err(Error::new_spanned(name, "StateSpace needs a struct"));
    };
    let Fields::Named(fields) = data.fields else {
        return Err(Error::new_spanned(name, "StateSpace needs named fields"));
    };
    if fields.named.is_empty()
        || !input.generics.params.is_empty()
        || input.generics.where_clause.is_some()
    {
        return Err(Error::new_spanned(
            name,
            "StateSpace needs a nonempty concrete record",
        ));
    }
    if delta.unraw() == name.unraw()
        || rate.unraw() == name.unraw()
        || delta.unraw() == rate.unraw()
    {
        return Err(Error::new_spanned(
            name,
            "state, increment and rate must have distinct names",
        ));
    }
    for attr in fields.named.iter().flat_map(|f| &f.attrs) {
        if attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr") {
            return Err(Error::new_spanned(
                attr,
                "conditional field attributes are not supported on #[derive(StateSpace)]",
            ));
        }
    }

    let names: Vec<_> = fields.named.iter().map(|f| &f.ident).collect();
    let visibility = fields.named.iter().map(|f| &f.vis);
    let types: Vec<_> = fields.named.iter().map(|f| &f.ty).collect();

    let mut has_local_fields = false;
    let mut spaces = Vec::new();
    for field in &fields.named {
        let chart = update_frame(field, &thaum)?;
        has_local_fields |= chart.is_some();
        let chart = chart.unwrap_or_else(|| quote!(#thaum::state::Linear));
        let ty = &field.ty;
        spaces.push(quote!(<#ty as #thaum::StateSpace<#chart>>));
    }

    // Only records with a single global additive chart can be affine.
    let affine = (!has_local_fields).then(|| quote! {
        impl #thaum::AffineState for #name {
            fn displacement(self) -> #delta {
                #delta { #(#names: <#types as #thaum::AffineState>::displacement(self.#names),)* }
            }

            fn try_from_origin(value: #delta) -> Result<Self, #thaum::StateError> {
                Ok(Self { #(#names: <#types as #thaum::AffineState>::try_from_origin(value.#names)?,)* })
            }
        }
    });

    Ok(quote! {
        #[derive(Clone, Copy, Debug, PartialEq, #thaum::QuantitySpace)]
        #[quantity_space(rate = #rate, crate = #thaum)]
        #vis struct #delta {
            #(#visibility #names: #spaces::Increment,)*
        }

        impl #thaum::TimeDerivative for #name {
            type Time = <#delta as #thaum::TimeDerivative>::Time;
            type Rate = #rate;
        }

        impl #thaum::StateSpace for #name {
            type Increment = #delta;

            fn retract(self, by: #delta) -> Result<Self, #thaum::StateError> {
                Ok(Self { #(#names: #spaces::retract(self.#names, by.#names)?,)* })
            }

            fn difference(self, base: Self) -> Result<#delta, #thaum::StateError> {
                Ok(#delta { #(#names: #spaces::difference(self.#names, base.#names)?,)* })
            }

            fn history_difference(
                self,
                current: Self,
                path: #thaum::state::StepPath<#delta>,
            ) -> Result<#delta, #thaum::StateError> {
                Ok(#delta { #(#names: #spaces::history_difference(
                    self.#names, current.#names, path.map(|step| step.#names),
                )?,)* })
            }

            fn is_finite(self) -> bool {
                true #(&& #spaces::is_finite(self.#names))*
            }

            fn chart_origin(self) -> #delta {
                #delta { #(#names: #spaces::chart_origin(self.#names),)* }
            }

            fn chart_state(self, value: #delta) -> Result<Self, #thaum::StateError> {
                Ok(Self { #(#names: #spaces::chart_state(self.#names, value.#names)?,)* })
            }

            fn rate_to_chart(at: #delta, rate: #rate) -> Option<#rate> {
                Some(#rate { #(#names: #spaces::rate_to_chart(at.#names, rate.#names)?,)* })
            }

            fn rate_from_chart(at: #delta, rate: #rate) -> Option<#rate> {
                Some(#rate { #(#names: #spaces::rate_from_chart(at.#names, rate.#names)?,)* })
            }

            fn error_reference(self, next: Self, step: #delta) -> #delta {
                #delta { #(#names: #spaces::error_reference(self.#names, next.#names, step.#names),)* }
            }
        }

        #affine
    })
}

fn update_frame(field: &syn::Field, thaum: &Path) -> Result<Option<TokenStream>> {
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
