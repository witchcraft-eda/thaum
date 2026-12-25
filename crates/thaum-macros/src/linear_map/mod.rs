use proc_macro2::TokenStream as Tokens;
use quote::quote;
use syn::ext::IdentExt;
use syn::{Error, Expr, ExprClosure, Ident, Path, Result, Token, braced};

use syn::{
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
};

mod equation;

struct Coefficient {
    input: Ident,
    value: Expr,
}

impl Parse for Coefficient {
    fn parse(input: ParseStream) -> Result<Self> {
        let name = input.parse()?;
        input.parse::<Token![:]>()?;

        Ok(Self {
            input: name,
            value: input.parse()?,
        })
    }
}
struct Row {
    output: Ident,
    coefficients: Punctuated<Coefficient, Token![,]>,
}

impl Parse for Row {
    fn parse(input: ParseStream) -> Result<Self> {
        let output = input.parse()?;
        input.parse::<Token![:]>()?;
        let content;
        braced!(content in input);

        Ok(Self {
            output,
            coefficients: content.parse_terminated(Coefficient::parse, Token![,])?,
        })
    }
}
struct NamedMap {
    from: Path,
    to: Path,
    rows: Punctuated<Row, Token![,]>,
}

impl Parse for NamedMap {
    fn parse(input: ParseStream) -> Result<Self> {
        let from = input.parse()?;
        input.parse::<Token![=>]>()?;
        let to = input.parse()?;
        let content;
        braced!(content in input);

        Ok(Self {
            from,
            to,
            rows: content.parse_terminated(Row::parse, Token![,])?,
        })
    }
}

pub(crate) struct MapInput {
    runtime: Path,
    body: Tokens,
}

impl Parse for MapInput {
    fn parse(input: ParseStream) -> Result<Self> {
        let runtime = input.parse()?;
        input.parse::<Token![;]>()?;

        Ok(Self {
            runtime,
            body: input.parse()?,
        })
    }
}

pub(crate) fn expand(input: MapInput) -> Result<Tokens> {
    let MapInput {
        runtime: thaum,
        body: input,
    } = input;

    if input
        .clone()
        .into_iter()
        .next()
        .is_some_and(|t| matches!(t, proc_macro2::TokenTree::Punct(p) if p.as_char() == '|'))
    {
        syn::parse2::<ExprClosure>(input).and_then(|map| equation::expand(map, &thaum))
    } else {
        syn::parse2::<NamedMap>(input).and_then(|map| named_map(map, &thaum))
    }
}

fn named_map(map: NamedMap, thaum: &Path) -> Result<Tokens> {
    let NamedMap { from, to, rows } = map;
    let mut entries = Vec::new();
    let mut outputs = std::collections::HashSet::new();

    for row in rows {
        let output = row.output;

        if !outputs.insert(output.unraw()) {
            return Err(Error::new_spanned(
                &output,
                format!("duplicate output row `{output}`"),
            ));
        }

        if row.coefficients.is_empty() {
            return Err(Error::new_spanned(
                &output,
                format!("empty row `{output}` in linear map. Omit the row for a zero output"),
            ));
        }

        let mut inputs = std::collections::HashSet::new();

        for coefficient in row.coefficients {
            let Coefficient { input, value } = coefficient;

            if !inputs.insert(input.unraw()) {
                return Err(Error::new_spanned(
                    &input,
                    format!("duplicate coefficient for `{input}` in row `{output}`"),
                ));
            }
            entries.push(quote!(.coefficient(<#to>::#output, <#from>::#input, #value)));
        }
    }

    Ok(quote!(#thaum::LinearMap::<#from, #to>::builder() #(#entries)* .build()))
}
