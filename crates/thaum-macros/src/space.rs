use crate::fields::RecordFields;
use proc_macro2::TokenStream as Tokens;
use quote::quote;
use syn::ext::IdentExt;
use syn::{Data, DeriveInput, Error, Fields, Ident, Path, Result};

pub(crate) fn expand(input: DeriveInput) -> Result<Tokens> {
    if !input.generics.params.is_empty() || input.generics.where_clause.is_some() {
        return Err(Error::new_spanned(
            input.generics,
            "QuantitySpace needs a concrete struct. Use quantity_space! to generate a record generic over a quantity family",
        ));
    }

    let mut rate: Option<Ident> = None;
    let mut runtime: Option<Path> = None;

    for attr in &input.attrs {
        if attr.path().is_ident("quantity_space") {
            attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("crate") {
                    if runtime.is_some() {
                        return Err(meta.error("duplicate `crate` option in quantity_space"));
                    }
                    runtime = Some(meta.value()?.parse()?);
                } else if meta.path.is_ident("rate") {
                    if rate.is_some() {
                        return Err(meta.error("duplicate `rate` option in quantity_space"));
                    }
                    rate = Some(meta.value()?.parse()?);
                } else {
                    return Err(meta.error("expected `rate = RateName` or `crate = path`"));
                }
                Ok(())
            })?;
        }
    }

    let thaum = runtime.unwrap_or_else(|| syn::parse_quote!(::thaum));
    let Data::Struct(data) = input.data else {
        return Err(Error::new_spanned(
            input.ident,
            "QuantitySpace requires a struct with named linear quantity fields",
        ));
    };

    let Fields::Named(fields) = data.fields else {
        return Err(Error::new_spanned(
            input.ident,
            "QuantitySpace requires named fields such as `struct Position { x: Length }`",
        ));
    };

    if fields.named.is_empty() {
        return Err(Error::new_spanned(
            input.ident,
            "QuantitySpace requires at least one field",
        ));
    }

    let names: Vec<_> = fields
        .named
        .iter()
        .map(|f| f.ident.as_ref().unwrap().clone())
        .collect();
    let types: Vec<_> = fields
        .named
        .iter()
        .map(|f| {
            let ty = &f.ty;
            quote!(#ty)
        })
        .collect();
    let visibility: Vec<_> = fields.named.iter().map(|f| f.vis.clone()).collect();
    let name = &input.ident;
    let mut result = space_impl(
        &quote!(#name),
        RecordFields {
            names: &names,
            types: &types,
            visibility: &visibility,
        },
        true,
        true,
        false,
        &thaum,
    );

    if let Some(rate) = rate {
        if rate.unraw() == name.unraw() {
            return Err(Error::new_spanned(
                rate,
                "rate and state must have different names",
            ));
        }

        let vis = input.vis;
        let rate_types: Vec<_> = types
            .iter()
            .map(|ty| quote!(<#ty as #thaum::TimeDerivative>::Rate))
            .collect();
        // Build this separately so quote repetitions retain their field correspondence.
        let first = &types[0];
        let time = quote!(<#first as #thaum::TimeDerivative>::Time);
        result.extend(quote! {
            #[derive(Clone, Copy, Debug, PartialEq)]
            #vis struct #rate {
                #(#visibility #names: #rate_types,)*
            }
        });
        result.extend(space_impl(
            &quote!(#rate),
            RecordFields {
                names: &names,
                types: &rate_types,
                visibility: &visibility,
            },
            false,
            true,
            false,
            &thaum,
        ));
        let scalar = quote!(<#first as #thaum::SpaceValue>::Scalar);
        result.extend(quote! {
            impl #thaum::TimeDerivative for #name {
                type Rate = #rate;
                type Time = #time;
            }
            impl #thaum::TimeDerivative for #rate {
                type Rate = #thaum::differentiation::PerSecond<Self>;
                type Time = #time;
            }
            impl #thaum::RateSpace for #rate {
                type State = #name;
                type Time = #time;

                fn scaled(self, factor: #scalar) -> Self {
                    let mut values = #thaum::QuantitySpace::into_coordinates(self);
                    for value in values.as_mut() { *value *= factor; }
                    <Self as #thaum::QuantitySpace>::from_coordinates(values)
                }

                fn integrated(self, dt: #time) -> #name {
                    #name {
                        #(#names: self.#names * dt,)*
                    }
                }
            }

            impl<__ThaumFactor: #thaum::RateFactor<Self>> ::core::ops::Mul<__ThaumFactor> for #rate {
                type Output = <__ThaumFactor as #thaum::RateFactor<Self>>::Output;

                fn mul(self, factor: __ThaumFactor) -> Self::Output {
                    #thaum::RateFactor::apply(factor, self)
                }
            }
        });
    } else {
        let first = &types[0];
        result.extend(quote! {
            impl #thaum::TimeDerivative for #name {
                type Rate = #thaum::differentiation::PerSecond<Self>;
                type Time = <#first as #thaum::TimeDerivative>::Time;
            }
        });
    }

    Ok(result)
}

pub(crate) fn space_impl(
    name: &Tokens,
    fields: RecordFields<'_>,
    scalar_mul: bool,
    derive_sum: bool,
    derive_zero: bool,
    thaum: &Path,
) -> Tokens {
    let RecordFields {
        names,
        types,
        visibility,
    } = fields;
    let first = &types[0];
    let scalar = quote!(<#first as #thaum::SpaceValue>::Scalar);
    let count = quote!((0 #(+ <#types as #thaum::SpaceValue>::DIMENSION)*));
    let mut offset = quote!(0);
    let mut indices = Vec::new();
    let mut ends = Vec::new();

    for ty in types {
        indices.push(offset.clone());
        offset = quote!((#offset + <#ty as #thaum::SpaceValue>::DIMENSION));
        ends.push(offset.clone());
    }

    let multiplication = scalar_mul.then(|| {
        quote! {
            impl ::core::ops::Mul<#scalar> for #name {
                type Output = Self;

                fn mul(self, rhs: #scalar) -> Self {
                    let mut values = #thaum::QuantitySpace::into_coordinates(self);
                    for value in values.as_mut() { *value *= rhs; }
                    <Self as #thaum::QuantitySpace>::from_coordinates(values)
                }
            }
        }
    });

    let read_coordinates = quote! {{
        let mut values = [<#scalar as #thaum::Zero>::zero(); #count];

        #(
            #thaum::SpaceValue::write_coordinates(
                self.#names,
                &mut values[#indices..#ends]
            );
        )*

        values
    }};
    let summation = derive_sum.then(|| accumulation_impl(name, &quote!(), fields, thaum));
    let zero_impl = derive_zero.then(|| {
        quote! {
            impl #thaum::Zero for #name
            where
                #(#types: #thaum::Zero,)*
            {
                const ZERO: Self = Self {
                    #(#names: <#types as #thaum::Zero>::ZERO,)*
                };

                fn is_zero(&self) -> bool {
                    true #(&& #thaum::Zero::is_zero(&self.#names))*
                }
            }
        }
    });

    quote! {
        impl #thaum::QuantitySpace for #name {
            type Scalar = #scalar;
            type Array<__ThaumT: Copy> = [__ThaumT; #count];
            const DIMENSION: usize = #count;

            fn splat<__ThaumT: Copy>(value: __ThaumT) -> Self::Array<__ThaumT> {
                [value; #count]
            }

            fn into_coordinates(self) -> Self::Array<Self::Scalar> {
                #read_coordinates
            }

            fn from_coordinates(values: Self::Array<Self::Scalar>) -> Self {
                Self {
                    #(#names: #thaum::SpaceValue::read_coordinates(&values[#indices..#ends]),)*
                }
            }
        }

        #zero_impl

        impl #name {
            #(
                #[allow(non_upper_case_globals)]
                #visibility const #names: #thaum::SpaceField<Self, #types> = #thaum::SpaceField::__new(#indices);
            )*
        }

        impl ::core::ops::Add for #name {
            type Output = Self;

            fn add(self, rhs: Self) -> Self {
                Self {
                    #(#names: self.#names + rhs.#names,)*
                }
            }
        }

        impl ::core::ops::Sub for #name {
            type Output = Self;

            fn sub(self, rhs: Self) -> Self {
                Self {
                    #(#names: self.#names - rhs.#names,)*
                }
            }
        }

        impl ::core::ops::AddAssign for #name {
            fn add_assign(&mut self, rhs: Self) {
                #(self.#names += rhs.#names;)*
            }
        }

        impl ::core::ops::SubAssign for #name {
            fn sub_assign(&mut self, rhs: Self) {
                #(self.#names -= rhs.#names;)*
            }
        }

        impl ::core::ops::Neg for #name {
            type Output = Self;

            fn neg(self) -> Self {
                Self {
                    #(#names: -self.#names,)*
                }
            }
        }

        #multiplication
        #summation

        impl ::core::ops::Div<#scalar> for #name {
            type Output = Self;

            fn div(self, rhs: #scalar) -> Self {
                let mut values = #thaum::QuantitySpace::into_coordinates(self);
                for value in values.as_mut() { *value /= rhs; }
                <Self as #thaum::QuantitySpace>::from_coordinates(values)
            }
        }

        impl ::core::ops::MulAssign<#scalar> for #name {
            fn mul_assign(&mut self, rhs: #scalar) {
                let mut values = #read_coordinates;
                for value in values.as_mut() { *value *= rhs; }
                *self = <Self as #thaum::QuantitySpace>::from_coordinates(values);
            }
        }

        impl ::core::ops::DivAssign<#scalar> for #name {
            fn div_assign(&mut self, rhs: #scalar) {
                let mut values = #read_coordinates;
                for value in values.as_mut() { *value /= rhs; }
                *self = <Self as #thaum::QuantitySpace>::from_coordinates(values);
            }
        }
    }
}

pub(crate) fn accumulation_impl(
    name: &Tokens,
    generics: &Tokens,
    fields: RecordFields<'_>,
    thaum: &Path,
) -> Tokens {
    let RecordFields { names, types, .. } = fields;
    let indices: Vec<_> = (0..names.len()).map(syn::Index::from).collect();
    let mut result = quote! {
        impl<#generics> #thaum::Accumulable for #name {
            type Total = Self;
            type State<__ThaumA: #thaum::SumAlgorithm> = (#(<#types as #thaum::Accumulable>::State<__ThaumA>,)*);
            fn start<__ThaumA: #thaum::SumAlgorithm>() -> Self::State<__ThaumA> {
                (#(<#types as #thaum::Accumulable>::start::<__ThaumA>(),)*)
            }
            fn accumulate<__ThaumA: #thaum::SumAlgorithm>(&self, state: &mut Self::State<__ThaumA>) {
                #(#thaum::Accumulable::accumulate::<__ThaumA>(&self.#names, &mut state.#indices);)*
            }
            fn merge<__ThaumA: #thaum::SumAlgorithm>(state: &mut Self::State<__ThaumA>, other: Self::State<__ThaumA>) {
                #(<#types as #thaum::Accumulable>::merge::<__ThaumA>(&mut state.#indices, other.#indices);)*
            }
            fn finish<__ThaumA: #thaum::SumAlgorithm>(state: Self::State<__ThaumA>) -> Self {
                Self { #(#names: <#types as #thaum::Accumulable>::finish::<__ThaumA>(state.#indices),)* }
            }
        }
    };
    result.extend(sum_impl(name, generics, thaum));
    result
}

pub(crate) fn sum_impl(name: &Tokens, generics: &Tokens, thaum: &Path) -> Tokens {
    quote! {
        impl<#generics> ::core::iter::Sum for #name
        where Self: #thaum::Accumulable<Total = Self>
        {
            fn sum<__ThaumI: ::core::iter::Iterator<Item = Self>>(iter: __ThaumI) -> Self {
                #thaum::SumExt::sum_with::<#thaum::Neumaier>(iter)
            }
        }

        impl<'__thaum_a, #generics> ::core::iter::Sum<&'__thaum_a Self> for #name
        where Self: #thaum::Accumulable<Total = Self> + '__thaum_a
        {
            fn sum<__ThaumI: ::core::iter::Iterator<Item = &'__thaum_a Self>>(iter: __ThaumI) -> Self {
                #thaum::SumExt::sum_with::<#thaum::Neumaier>(iter)
            }
        }
    }
}
