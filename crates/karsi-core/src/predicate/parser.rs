use std::collections::BTreeSet;

use super::solver::{is_int_var, Atom, Expr, IntOp};
use super::validate_symbolic_value;

const MAX_EXPR_BYTES: usize = 2048;
const MAX_AST_DEPTH: usize = 24;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Ident(String),
    Str(String),
    Int(i64),
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    And,
    Or,
    Not,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    True,
    False,
}

fn tokenize(input: &str) -> Result<Vec<Token>, String> {
    if input.len() > MAX_EXPR_BYTES {
        return Err(format!(
            "guard expression length {} exceeds max {} bytes",
            input.len(),
            MAX_EXPR_BYTES
        ));
    }
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        match ch {
            '(' => {
                out.push(Token::LParen);
                i += 1;
            }
            ')' => {
                out.push(Token::RParen);
                i += 1;
            }
            '[' => {
                out.push(Token::LBracket);
                i += 1;
            }
            ']' => {
                out.push(Token::RBracket);
                i += 1;
            }
            ',' => {
                out.push(Token::Comma);
                i += 1;
            }
            '&' => {
                if i + 1 < chars.len() && chars[i + 1] == '&' {
                    out.push(Token::And);
                    i += 2;
                } else {
                    return Err("unexpected single '&' (use '&&' or 'and')".into());
                }
            }
            '|' => {
                if i + 1 < chars.len() && chars[i + 1] == '|' {
                    out.push(Token::Or);
                    i += 2;
                } else {
                    return Err("unexpected single '|' (use '||' or 'or')".into());
                }
            }
            '!' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push(Token::Ne);
                    i += 2;
                } else {
                    out.push(Token::Not);
                    i += 1;
                }
            }
            '=' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push(Token::Eq);
                    i += 2;
                } else {
                    return Err("unexpected single '=' (use '==')".into());
                }
            }
            '<' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push(Token::Le);
                    i += 2;
                } else {
                    out.push(Token::Lt);
                    i += 1;
                }
            }
            '>' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push(Token::Ge);
                    i += 2;
                } else {
                    out.push(Token::Gt);
                    i += 1;
                }
            }
            '"' | '\'' => {
                let quote = ch;
                i += 1;
                let mut buf = String::new();
                let mut closed = false;
                while i < chars.len() {
                    let c = chars[i];
                    if c == '\\' && i + 1 < chars.len() {
                        buf.push(chars[i + 1]);
                        i += 2;
                        continue;
                    }
                    if c == quote {
                        closed = true;
                        i += 1;
                        break;
                    }
                    buf.push(c);
                    i += 1;
                }
                if !closed {
                    return Err("unterminated string literal in guard expression".into());
                }
                out.push(Token::Str(buf));
            }
            c if c.is_ascii_digit()
                || (c == '-' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit()) =>
            {
                let start = i;
                i += 1;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                let val = s
                    .parse::<i64>()
                    .map_err(|e| format!("invalid integer '{s}': {e}"))?;
                out.push(Token::Int(val));
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                i += 1;
                while i < chars.len()
                    && (chars[i].is_ascii_alphanumeric()
                        || chars[i] == '_'
                        || chars[i] == '.'
                        || chars[i] == '-')
                {
                    i += 1;
                }
                let raw: String = chars[start..i].iter().collect();
                let low = raw.to_ascii_lowercase();
                match low.as_str() {
                    "and" => out.push(Token::And),
                    "or" => out.push(Token::Or),
                    "not" => out.push(Token::Not),
                    "in" => out.push(Token::In),
                    "true" => out.push(Token::True),
                    "false" => out.push(Token::False),
                    _ => out.push(Token::Ident(low)),
                }
            }
            other => {
                return Err(format!(
                    "unexpected character '{other}' in guard expression"
                ))
            }
        }
    }
    Ok(out)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        if self.pos < self.tokens.len() {
            let t = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn parse_or(&mut self, depth: usize) -> Result<Expr, String> {
        if depth > MAX_AST_DEPTH {
            return Err("guard expression exceeds max nesting depth".into());
        }
        let mut left = self.parse_and(depth + 1)?;
        while matches!(self.peek(), Some(Token::Or)) {
            self.next();
            let right = self.parse_and(depth + 1)?;
            left = Expr::Or(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_and(&mut self, depth: usize) -> Result<Expr, String> {
        if depth > MAX_AST_DEPTH {
            return Err("guard expression exceeds max nesting depth".into());
        }
        let mut left = self.parse_unary(depth + 1)?;
        while matches!(self.peek(), Some(Token::And)) {
            self.next();
            let right = self.parse_unary(depth + 1)?;
            left = Expr::And(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_unary(&mut self, depth: usize) -> Result<Expr, String> {
        if depth > MAX_AST_DEPTH {
            return Err("guard expression exceeds max nesting depth".into());
        }
        if matches!(self.peek(), Some(Token::Not)) {
            self.next();
            let inner = self.parse_unary(depth + 1)?;
            return Ok(Expr::Not(Box::new(inner)));
        }
        self.parse_primary(depth + 1)
    }

    fn parse_primary(&mut self, depth: usize) -> Result<Expr, String> {
        match self.next() {
            Some(Token::True) => Ok(Expr::Bool(true)),
            Some(Token::False) => Ok(Expr::Bool(false)),
            Some(Token::LParen) => {
                let inner = self.parse_or(depth + 1)?;
                match self.next() {
                    Some(Token::RParen) => Ok(inner),
                    _ => Err("expected closing ')' in guard expression".into()),
                }
            }
            Some(Token::Ident(var)) => self.parse_atom(var),
            Some(other) => Err(format!("unexpected token {other:?} in guard expression")),
            None => Err("unexpected end of guard expression".into()),
        }
    }

    fn parse_atom(&mut self, var: String) -> Result<Expr, String> {
        let is_int = is_int_var(&var);
        match self.next() {
            Some(Token::Eq) => {
                if is_int {
                    let v = self.expect_int(&var)?;
                    Ok(Expr::Atom(Atom::IntCmp {
                        var,
                        op: IntOp::Eq,
                        val: v,
                    }))
                } else {
                    let s = self.expect_sym(&var)?;
                    let mut vals = BTreeSet::new();
                    vals.insert(s);
                    Ok(Expr::Atom(Atom::SymIn {
                        var,
                        vals,
                        negated: false,
                    }))
                }
            }
            Some(Token::Ne) => {
                if is_int {
                    let v = self.expect_int(&var)?;
                    Ok(Expr::Atom(Atom::IntCmp {
                        var,
                        op: IntOp::Ne,
                        val: v,
                    }))
                } else {
                    let s = self.expect_sym(&var)?;
                    let mut vals = BTreeSet::new();
                    vals.insert(s);
                    Ok(Expr::Atom(Atom::SymIn {
                        var,
                        vals,
                        negated: true,
                    }))
                }
            }
            Some(op_tok @ (Token::Lt | Token::Le | Token::Gt | Token::Ge)) => {
                if !is_int {
                    return Err(format!(
                        "relational operator on non-integer variable '{var}'"
                    ));
                }
                let v = self.expect_int(&var)?;
                let op = match op_tok {
                    Token::Lt => IntOp::Lt,
                    Token::Le => IntOp::Le,
                    Token::Gt => IntOp::Gt,
                    _ => IntOp::Ge,
                };
                Ok(Expr::Atom(Atom::IntCmp { var, op, val: v }))
            }
            Some(Token::In) => self.parse_in_list(var, is_int, false),
            Some(Token::Not) => match self.next() {
                Some(Token::In) => self.parse_in_list(var, is_int, true),
                _ => Err(format!("expected 'in' after 'not' for variable '{var}'")),
            },
            other => Err(format!(
                "expected comparison operator after '{var}', got {other:?}"
            )),
        }
    }

    fn expect_int(&mut self, var: &str) -> Result<i64, String> {
        match self.next() {
            Some(Token::Int(v)) => Ok(v),
            other => Err(format!(
                "expected integer literal for '{var}', got {other:?}"
            )),
        }
    }

    fn expect_sym(&mut self, var: &str) -> Result<String, String> {
        match self.next() {
            Some(Token::Str(s) | Token::Ident(s)) => validate_symbolic_value(var, &s),
            Some(Token::True) => validate_symbolic_value(var, "true"),
            Some(Token::False) => validate_symbolic_value(var, "false"),
            other => Err(format!(
                "expected string or symbolic literal for '{var}', got {other:?}"
            )),
        }
    }

    fn parse_in_list(&mut self, var: String, is_int: bool, negated: bool) -> Result<Expr, String> {
        if !matches!(self.next(), Some(Token::LBracket)) {
            return Err(format!("expected '[' after 'in' for '{var}'"));
        }
        if matches!(self.peek(), Some(Token::RBracket)) {
            self.next();
            return Err(format!("empty list in '{var} in []'"));
        }
        if is_int {
            let mut vals = BTreeSet::new();
            loop {
                vals.insert(self.expect_int(&var)?);
                match self.next() {
                    Some(Token::Comma) => {
                        if matches!(self.peek(), Some(Token::RBracket)) {
                            self.next();
                            break;
                        }
                    }
                    Some(Token::RBracket) => break,
                    other => return Err(format!("expected ',' or ']' in list, got {other:?}")),
                }
            }
            Ok(Expr::Atom(Atom::IntIn { var, vals, negated }))
        } else {
            let mut vals = BTreeSet::new();
            loop {
                vals.insert(self.expect_sym(&var)?);
                match self.next() {
                    Some(Token::Comma) => {
                        if matches!(self.peek(), Some(Token::RBracket)) {
                            self.next();
                            break;
                        }
                    }
                    Some(Token::RBracket) => break,
                    other => return Err(format!("expected ',' or ']' in list, got {other:?}")),
                }
            }
            Ok(Expr::Atom(Atom::SymIn { var, vals, negated }))
        }
    }
}

pub(super) fn parse_guard_expr(raw: &str, default_bool: bool) -> Result<Expr, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Expr::Bool(default_bool));
    }
    let tokens = tokenize(trimmed)?;
    if tokens.is_empty() {
        return Ok(Expr::Bool(default_bool));
    }
    let mut parser = Parser { tokens, pos: 0 };
    let expr = parser.parse_or(0)?;
    if let Some(extra) = parser.peek() {
        return Err(format!("unexpected trailing token {extra:?}"));
    }
    Ok(expr)
}
