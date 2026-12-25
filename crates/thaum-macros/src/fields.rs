//! Field metadata shared by concrete and family state declarations.
use proc_macro2::TokenStream as Tokens;
use syn::{Ident, Visibility};

#[derive(Clone, Copy)]
pub(crate) struct RecordFields<'a> {
    pub names: &'a [Ident],
    pub visibility: &'a [Visibility],
    pub types: &'a [Tokens],
}
