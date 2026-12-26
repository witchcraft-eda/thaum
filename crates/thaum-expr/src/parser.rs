//! Recursive-descent parser for dimensional expressions and SI/SPICE literals.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};

use thaum::parsing::Dimension;
use thaum::{DynQuantity, SpiceCaseMode, SpiceDialect};

use crate::ExprError;
use crate::ast::{Expr, UnaryOp};

const MAX_PARSE_DEPTH: usize = 128;

/// Parse an arithmetic expression string into an untyped [`Expr`] AST.
///
/// Supports decimal and scientific numbers, SI and SPICE physical quantity
/// literals (`3.3 V`, `10 kOhm`, `10kohm`, `4.7pF`, `100 MHz`, `1.2 mA`,
/// `50 ohm`, `10 nm`, `2 ns`, `1 mW`), identifiers, unary `+`/`-`, binary
/// `+`, `-`, `*`, `/`, right-associative `^`, parentheses, and unary math
/// functions (`sqrt`, `sin`, `cos`, `tan`, `exp`, `ln`, `log10`, `abs`,
/// `db20`, `db10`).
///
/// Bare identifiers such as `pi` and `e` remain [`Expr::Var`] nodes at parse
/// time so [`crate::TypedExpr::compile`] can resolve variables bound in a
/// [`crate::DimEnv`] before falling back to mathematical constants.
///
/// # Errors
///
/// Returns [`ExprError::Parse`] on malformed syntax, unexpected tokens,
/// unknown functions, unknown unit suffixes, or excessive nesting depth, or
/// [`ExprError::NonFiniteValue`] if a numeric literal overflows `f64`.
pub fn parse_expr(source: &str) -> Result<Expr, ExprError> {
    let mut parser = Parser::new(source);
    let expr = parser.parse_add(0)?;

    parser.skip_ws();

    if parser.pos < parser.source.len() {
        return Err(parser.err(format!(
            "unexpected trailing input '{}'",
            &parser.source[parser.pos..]
        )));
    }

    Ok(expr)
}

struct Parser<'a> {
    source: &'a str,
    pos: usize,
}

impl<'a> Parser<'a> {
    const fn new(source: &'a str) -> Self {
        Self { source, pos: 0 }
    }

    fn err(&self, message: impl Into<String>) -> ExprError {
        ExprError::Parse {
            position: self.pos,
            message: message.into(),
        }
    }

    fn err_at(&self, position: usize, message: impl Into<String>) -> ExprError {
        ExprError::Parse {
            position,
            message: message.into(),
        }
    }

    fn rest(&self) -> &'a str {
        &self.source[self.pos..]
    }

    fn peek_char(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn bump_char(&mut self) -> Option<char> {
        let ch = self.peek_char()?;
        self.pos += ch.len_utf8();

        Some(ch)
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.peek_char() {
            if ch.is_ascii_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn skip_inline_space(&mut self) {
        while let Some(ch) = self.peek_char() {
            if matches!(ch, ' ' | '\t') {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn check_depth(&self, depth: usize) -> Result<(), ExprError> {
        if depth > MAX_PARSE_DEPTH {
            return Err(self.err("expression nesting depth exceeds limit"));
        }

        Ok(())
    }

    fn parse_add(&mut self, depth: usize) -> Result<Expr, ExprError> {
        self.check_depth(depth)?;

        let mut lhs = self.parse_mul(depth + 1)?;

        loop {
            self.skip_ws();

            match self.peek_char() {
                Some('+') => {
                    self.bump_char();
                    let rhs = self.parse_mul(depth + 1)?;
                    lhs = Expr::Add(Box::new(lhs), Box::new(rhs));
                }
                Some('-') => {
                    self.bump_char();
                    let rhs = self.parse_mul(depth + 1)?;
                    lhs = Expr::Sub(Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }

        Ok(lhs)
    }

    fn parse_mul(&mut self, depth: usize) -> Result<Expr, ExprError> {
        self.check_depth(depth)?;

        let mut lhs = self.parse_unary(depth + 1)?;

        loop {
            self.skip_ws();

            match self.peek_char() {
                Some('*') => {
                    self.bump_char();
                    let rhs = self.parse_unary(depth + 1)?;
                    lhs = Expr::Mul(Box::new(lhs), Box::new(rhs));
                }
                Some('/') => {
                    self.bump_char();
                    let rhs = self.parse_unary(depth + 1)?;
                    lhs = Expr::Div(Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }

        Ok(lhs)
    }

    fn parse_unary(&mut self, depth: usize) -> Result<Expr, ExprError> {
        self.check_depth(depth)?;
        self.skip_ws();

        match self.peek_char() {
            Some('-') => {
                self.bump_char();
                let operand = self.parse_unary(depth + 1)?;

                Ok(Expr::Neg(Box::new(operand)))
            }
            Some('+') => {
                self.bump_char();
                self.parse_unary(depth + 1)
            }
            _ => self.parse_pow(depth + 1),
        }
    }

    fn parse_pow(&mut self, depth: usize) -> Result<Expr, ExprError> {
        self.check_depth(depth)?;

        let base = self.parse_primary(depth + 1)?;
        self.skip_ws();

        if self.peek_char() == Some('^') {
            self.bump_char();
            let exponent = self.parse_unary(depth + 1)?;

            return Ok(Expr::Pow(Box::new(base), Box::new(exponent)));
        }

        Ok(base)
    }

    fn parse_primary(&mut self, depth: usize) -> Result<Expr, ExprError> {
        self.check_depth(depth)?;
        self.skip_ws();

        let Some(ch) = self.peek_char() else {
            return Err(self.err("unexpected end of expression"));
        };

        if ch == '(' {
            self.bump_char();
            let inner = self.parse_add(depth + 1)?;
            self.skip_ws();

            if self.peek_char() != Some(')') {
                return Err(self.err("expected ')'"));
            }

            self.bump_char();
            return Ok(inner);
        }

        if ch.is_ascii_digit() || (ch == '.' && self.peek_second_is_digit()) {
            return self.parse_number_or_quantity();
        }

        if is_ident_start(ch) {
            return self.parse_ident_or_call(depth);
        }

        Err(self.err(format!("unexpected character '{ch}'")))
    }

    fn peek_second_is_digit(&self) -> bool {
        let mut chars = self.rest().chars();
        let _ = chars.next();

        chars.next().is_some_and(|c| c.is_ascii_digit())
    }

    fn parse_number_or_quantity(&mut self) -> Result<Expr, ExprError> {
        let start = self.pos;
        let num_str = self.consume_number_token()?;

        let after_num = self.pos;
        self.skip_inline_space();

        if self.peek_char().is_some_and(is_unit_start) {
            let unit_start = self.pos;
            let unit_str = self.consume_unit_token();
            let quantity = parse_physical_literal(num_str, unit_str, start, unit_start)?;

            return Ok(Expr::Const(quantity));
        }

        self.pos = after_num;

        let value: f64 = num_str
            .parse()
            .map_err(|_| self.err_at(start, format!("invalid numeric literal '{num_str}'")))?;

        if !value.is_finite() {
            return Err(ExprError::NonFiniteValue);
        }

        Ok(Expr::Const(DynQuantity::from_si(
            value,
            Dimension::DIMENSIONLESS,
        )))
    }

    fn consume_number_token(&mut self) -> Result<&'a str, ExprError> {
        let start = self.pos;
        let bytes = self.source.as_bytes();
        let n = bytes.len();
        let mut saw_digit = false;

        while self.pos < n && bytes[self.pos].is_ascii_digit() {
            saw_digit = true;
            self.pos += 1;
        }

        if self.pos < n && bytes[self.pos] == b'.' {
            self.pos += 1;

            while self.pos < n && bytes[self.pos].is_ascii_digit() {
                saw_digit = true;
                self.pos += 1;
            }
        }

        if !saw_digit {
            return Err(self.err_at(start, "expected numeric literal"));
        }

        if self.pos < n && matches!(bytes[self.pos], b'e' | b'E') {
            let save = self.pos;
            self.pos += 1;

            if self.pos < n && matches!(bytes[self.pos], b'+' | b'-') {
                self.pos += 1;
            }

            let exp_digits_start = self.pos;
            while self.pos < n && bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }

            if self.pos == exp_digits_start {
                self.pos = save;
            }
        }

        Ok(&self.source[start..self.pos])
    }

    fn consume_unit_token(&mut self) -> &'a str {
        let start = self.pos;

        while let Some(ch) = self.peek_char() {
            if is_unit_continue(ch) {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }

        &self.source[start..self.pos]
    }

    fn parse_ident_or_call(&mut self, depth: usize) -> Result<Expr, ExprError> {
        let start = self.pos;

        while let Some(ch) = self.peek_char() {
            if is_ident_continue(ch) {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }

        let ident = &self.source[start..self.pos];
        let after_ident = self.pos;
        self.skip_ws();

        if self.peek_char() == Some('(') {
            self.bump_char();

            let op = parse_unary_op(ident)
                .ok_or_else(|| self.err_at(start, format!("unknown function '{ident}'")))?;

            let arg = self.parse_add(depth + 1)?;
            self.skip_ws();

            if self.peek_char() != Some(')') {
                return Err(self.err("expected ')' after function argument"));
            }

            self.bump_char();
            return Ok(Expr::Unary(op, Box::new(arg)));
        }

        self.pos = after_ident;

        Ok(Expr::Var(ident.to_string()))
    }
}

fn parse_physical_literal(
    num_str: &str,
    unit_str: &str,
    literal_pos: usize,
    unit_pos: usize,
) -> Result<DynQuantity, ExprError> {
    let spaced = format!("{num_str} {unit_str}");
    let attached = format!("{num_str}{unit_str}");

    let parsed = DynQuantity::parse(&spaced)
        .or_else(|_| {
            DynQuantity::parse_spice_with(SpiceDialect::new(SpiceCaseMode::SiRoundTrip), &attached)
        })
        .or_else(|_| DynQuantity::parse_ucum(&spaced))
        .map_err(|_| ExprError::Parse {
            position: unit_pos,
            message: format!("unrecognized unit literal '{num_str} {unit_str}'"),
        })?;

    if !parsed.is_finite() {
        return Err(ExprError::NonFiniteValue);
    }

    let _ = literal_pos;

    Ok(parsed)
}

fn parse_unary_op(name: &str) -> Option<UnaryOp> {
    match name {
        "sin" => Some(UnaryOp::Sin),
        "cos" => Some(UnaryOp::Cos),
        "tan" => Some(UnaryOp::Tan),
        "exp" => Some(UnaryOp::Exp),
        "ln" => Some(UnaryOp::Ln),
        "log10" => Some(UnaryOp::Log10),
        "abs" => Some(UnaryOp::Abs),
        "db20" => Some(UnaryOp::Db20),
        "db10" => Some(UnaryOp::Db10),
        "sqrt" => Some(UnaryOp::Sqrt),
        _ => None,
    }
}

const fn is_ident_start(ch: char) -> bool {
    ch.is_ascii_alphabetic() || ch == '_'
}

const fn is_ident_continue(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

const fn is_unit_symbol_char(ch: char) -> bool {
    matches!(ch, 'µ' | 'μ' | 'Ω' | 'Ω' | 'ω' | '°' | '℃' | '℉' | 'Å')
}

const fn is_unit_start(ch: char) -> bool {
    ch.is_ascii_alphabetic() || is_unit_symbol_char(ch)
}

const fn is_unit_continue(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_' || is_unit_symbol_char(ch)
}
