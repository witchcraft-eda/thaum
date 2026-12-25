use proc_macro2::{Span, TokenStream as Tokens};
use quote::{format_ident, quote};
use syn::{
    BinOp, Error, Expr, ExprClosure, ExprMacro, ExprPath, Ident, Member, Pat, Path, Result, UnOp,
};

use std::collections::BTreeMap;
use syn::ext::IdentExt;
use syn::visit::Visit;

fn is_state(path: &Path, state: &Ident) -> bool {
    path.get_ident()
        .is_some_and(|name| name.unraw() == state.unraw())
}

struct StateUse<'a> {
    state: &'a Ident,
    found: bool,
    macro_found: bool,
}

impl<'ast> Visit<'ast> for StateUse<'_> {
    fn visit_expr_path(&mut self, path: &'ast ExprPath) {
        if is_state(&path.path, self.state) {
            self.found = true;
        }
        syn::visit::visit_expr_path(self, path);
    }

    fn visit_expr_macro(&mut self, _: &'ast ExprMacro) {
        self.macro_found = true;
    }
}

// Combine `x` and `r#x` under one key. Emit the original identifier since
// a field such as `r#type` requires the raw spelling in generated code.
#[derive(Clone)]
enum TermExpr {
    Identity,
    Neg(Box<TermExpr>),
    MulLeft(Tokens, Box<TermExpr>),
    MulRight(Box<TermExpr>, Tokens),
    Div(Box<TermExpr>, Tokens),
    Sum(Box<TermExpr>, BinOp, Box<TermExpr>),
}

impl TermExpr {
    fn emit(&self, var: &Ident) -> Tokens {
        match self {
            Self::Identity => quote!(#var),
            Self::Neg(inner) => {
                let inner = inner.emit(var);
                quote!(-(#inner))
            }
            Self::MulLeft(c, inner) => {
                let inner = inner.emit(var);
                quote!((#c) * (#inner))
            }
            Self::MulRight(inner, c) => {
                let inner = inner.emit(var);
                quote!((#inner) * (#c))
            }
            Self::Div(inner, c) => {
                let inner = inner.emit(var);
                quote!((#inner) / (#c))
            }
            Self::Sum(lhs, op, rhs) => {
                let lhs = lhs.emit(var);
                let rhs = rhs.emit(var);
                quote!((#lhs) #op (#rhs))
            }
        }
    }
}

type Terms = BTreeMap<Ident, (Ident, TermExpr)>;
enum Linear {
    Constant(Tokens),
    Terms(Terms),
}

fn transform_terms(terms: Terms, transform: impl Fn(TermExpr) -> TermExpr) -> Linear {
    Linear::Terms(
        terms
            .into_iter()
            .map(|(key, (field, value))| (key, (field, transform(value))))
            .collect(),
    )
}

struct Extractor {
    state: Ident,
    captures: Vec<Tokens>,
}

impl Extractor {
    fn extract(&mut self, expr: &Expr) -> Result<Linear> {
        let mut usage = StateUse {
            state: &self.state,
            found: false,
            macro_found: false,
        };
        usage.visit_expr(expr);

        if usage.macro_found {
            return Err(Error::new_spanned(
                expr,
                "macros are not supported inside linear equations",
            ));
        }

        if !usage.found {
            let mut captured = expr;
            loop {
                captured = match captured {
                    Expr::Paren(group) => &group.expr,
                    Expr::Group(group) => &group.expr,
                    _ => break,
                };
            }

            let name = format_ident!(
                "__thaum_coefficient_{}",
                self.captures.len(),
                span = Span::mixed_site()
            );
            self.captures.push(quote!(let #name = #captured;));
            return Ok(Linear::Constant(quote!(#name)));
        }

        match expr {
            Expr::Field(field) => {
                if let (Expr::Path(base), Member::Named(member)) = (&*field.base, &field.member)
                    && is_state(&base.path, &self.state)
                {
                    return Ok(Linear::Terms(BTreeMap::from([(
                        member.unraw(),
                        (member.clone(), TermExpr::Identity),
                    )])));
                }
            }
            Expr::Paren(p) => return self.extract(&p.expr),
            Expr::Group(p) => return self.extract(&p.expr),
            Expr::Unary(unary) if matches!(unary.op, UnOp::Neg(_)) => {
                return Ok(match self.extract(&unary.expr)? {
                    Linear::Terms(terms) => {
                        transform_terms(terms, |value| TermExpr::Neg(Box::new(value)))
                    }
                    Linear::Constant(_) => unreachable!(),
                });
            }
            Expr::Binary(binary) => {
                let left = self.extract(&binary.left)?;
                let right = self.extract(&binary.right)?;
                return match (&binary.op, left, right) {
                    (BinOp::Add(_) | BinOp::Sub(_), Linear::Terms(mut a), Linear::Terms(b)) => {
                        let op = binary.op;

                        for (key, (field, value)) in b {
                            let combined = if let Some((_, previous)) = a.remove(&key) {
                                TermExpr::Sum(Box::new(previous), op, Box::new(value))
                            } else if matches!(binary.op, BinOp::Sub(_)) {
                                TermExpr::Neg(Box::new(value))
                            } else {
                                value
                            };
                            a.insert(key, (field, combined));
                        }

                        Ok(Linear::Terms(a))
                    }
                    (BinOp::Mul(_), Linear::Constant(c), Linear::Terms(terms)) => {
                        Ok(transform_terms(terms, |value| {
                            TermExpr::MulLeft(c.clone(), Box::new(value))
                        }))
                    }
                    (BinOp::Mul(_), Linear::Terms(terms), Linear::Constant(c)) => {
                        Ok(transform_terms(terms, |value| {
                            TermExpr::MulRight(Box::new(value), c.clone())
                        }))
                    }
                    (BinOp::Div(_), Linear::Terms(terms), Linear::Constant(c)) => {
                        Ok(transform_terms(terms, |value| {
                            TermExpr::Div(Box::new(value), c.clone())
                        }))
                    }
                    (BinOp::Mul(_), Linear::Terms(_), Linear::Terms(_)) => Err(Error::new_spanned(
                        binary,
                        "a linear map cannot multiply two expressions that depend on the input",
                    )),
                    (BinOp::Div(_), _, Linear::Terms(_)) => Err(Error::new_spanned(
                        &binary.right,
                        "the divisor in a linear map must be independent of the input",
                    )),
                    (BinOp::Add(_) | BinOp::Sub(_), _, _) => Err(Error::new_spanned(
                        binary,
                        "add constant forcing after applying the linear map",
                    )),
                    _ => Err(Error::new_spanned(
                        binary,
                        "expected linear arithmetic with +, -, * or /",
                    )),
                };
            }
            _ => {}
        }

        Err(Error::new_spanned(
            expr,
            "use linear arithmetic on direct input fields such as `state.x`",
        ))
    }
}

pub(super) fn expand(closure: ExprClosure, thaum: &Path) -> Result<Tokens> {
    if closure.inputs.len() != 1 {
        return Err(Error::new_spanned(
            closure.inputs,
            "expected one typed input space",
        ));
    }

    let Pat::Type(input) = &closure.inputs[0] else {
        return Err(Error::new_spanned(
            &closure.inputs[0],
            "expected `state: Space`",
        ));
    };

    let Pat::Ident(state) = &*input.pat else {
        return Err(Error::new_spanned(&input.pat, "expected an input name"));
    };

    if state.by_ref.is_some() || state.mutability.is_some() || state.subpat.is_some() {
        return Err(Error::new_spanned(state, "expected a plain input name"));
    }

    let Expr::Struct(output) = &*closure.body else {
        return Err(Error::new_spanned(
            &closure.body,
            "expected an output space struct literal",
        ));
    };

    if output.rest.is_some() {
        return Err(Error::new_spanned(
            output,
            "struct update syntax is not supported",
        ));
    }

    let from = &input.ty;
    let to = &output.path;
    let mut extractor = Extractor {
        state: state.ident.clone(),
        captures: Vec::new(),
    };

    let mut entries = Vec::new();
    let mut rows = std::collections::HashSet::new();

    // Both the coefficient captures and the matrix entries are generated
    // outside the struct literal. A conditional row would lose its guard.
    for attr in output
        .attrs
        .iter()
        .chain(output.fields.iter().flat_map(|f| &f.attrs))
    {
        if attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr") {
            return Err(Error::new_spanned(
                attr,
                "apply conditional attributes to the whole linear_map! invocation, or omit the row for a zero output",
            ));
        }
    }

    let basis_var = format_ident!("__thaum_basis", span = Span::mixed_site());
    for field in &output.fields {
        let Member::Named(row) = &field.member else {
            return Err(Error::new_spanned(field, "expected a named output field"));
        };

        if !rows.insert(row.unraw()) {
            return Err(Error::new_spanned(
                row,
                format!("duplicate output equation for `{row}`"),
            ));
        }

        let Linear::Terms(terms) = extractor.extract(&field.expr)? else {
            return Err(Error::new_spanned(
                &field.expr,
                "constant forcing belongs outside the linear map",
            ));
        };

        for (_, (column, expr)) in terms {
            let body = expr.emit(&basis_var);
            entries.push(quote!(.coefficient_from_fn(
                <#to>::#row,
                <#from>::#column,
                |#basis_var| #body,
            )));
        }
    }

    let captures = extractor.captures;

    Ok(quote!({
        #(#captures)*

        #thaum::LinearMap::<#from, #to>::builder()
            #(#entries)*
            .build()
    }))
}
