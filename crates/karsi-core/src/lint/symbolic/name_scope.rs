//! Names that a Python kernel reads but never binds (`KP21 undefined-name`), found without a run.
//!
//! Host functions follow Python: a name is undefined only if no statement of the function, of an
//! enclosing function, or of the module binds it, in any order.
//!
//! `@triton.jit` functions follow the Triton compiler, which visits the body from top to bottom and
//! drops the names that a block binds first when the block ends: always for `while` and for a `for`
//! over `range`, and for an `if` on a device value unless both branches bind the name. A
//! `tl.static_range` loop and an `if` on a compile-time value are expanded in place, so their names
//! stay.
//!
//! The check stays silent where the answer depends on something the source does not show (a
//! `constexpr` test, an argument that may be a constant) and on files that change their own
//! namespace.

use std::collections::{HashMap, HashSet};

use super::py_ast::{build_logical_lines, parse_expr, BinOp, LogicalLine, PyExpr, UnaryOp};
use crate::lint::{excerpt_of, LintDiagnostic, Severity};

/// Nesting beyond this is not kernel code; the check gives up on the file.
const MAX_NESTING: usize = 64;

/// A file with one of these can bind names that no statement shows.
const OWN_NAMESPACE: [&str; 7] = [
    "exec(",
    "globals()",
    "locals()",
    "vars()",
    "sys.modules",
    "builtins.",
    "global_enum",
];

/// Appends one `KP21` error for each name that a function reads and cannot see.
pub(crate) fn check_undefined_names(
    source: &str,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
) {
    if OWN_NAMESPACE.iter().any(|k| source.contains(k)) {
        return;
    }
    let lines = build_logical_lines(source);
    let mut at = 0usize;
    let Some(body) = parse_block(&lines, &mut at, None, 0) else {
        return;
    };
    let mut module = Bindings::default();
    collect(&body, &mut module);
    collect_globals(&body, &mut module);
    // Without an import this is a fragment, which cannot run as a file.
    if module.star_import || !module.has_import {
        return;
    }
    let mut check = Check {
        raw_lines,
        diags,
        said: HashSet::new(),
        guarded: false,
    };
    check.host_stmts(&body, 0, &mut vec![module.names]);
}

// --- Tokens ------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Name,
    Literal,
    Op,
}

#[derive(Debug, Clone, Copy)]
struct Tok<'a> {
    kind: Kind,
    s: &'a str,
    /// Brackets that enclose the token. A bracket has the depth of the text outside it.
    depth: usize,
    /// Byte offset in the logical line.
    pos: usize,
}

impl Tok<'_> {
    fn is_op(&self, op: &str) -> bool {
        self.kind == Kind::Op && self.s == op
    }
    fn is_word(&self, w: &str) -> bool {
        self.kind == Kind::Name && self.s == w
    }
}

/// `items` from `i` on; nothing when `i` is past the end.
fn after<T>(items: &[T], i: usize) -> &[T] {
    items.get(i..).unwrap_or_default()
}

/// The first `n` of `items`, or all of them.
fn before<T>(items: &[T], n: usize) -> &[T] {
    items.get(..n).unwrap_or(items)
}

/// `text` between two byte positions; empty when they do not cut it at characters.
fn cut(text: &str, from: usize, to: usize) -> &str {
    text.get(from..to).unwrap_or("")
}

const OPS: [&str; 30] = [
    "**=", "//=", ">>=", "<<=", "...", "==", "!=", "<=", ">=", ":=", "->", "+=", "-=", "*=", "/=",
    "%=", "&=", "|=", "^=", "@=", "**", "//", "<<", ">>", "=", ":", ",", ".", "*", "/",
];

/// The length of the string that starts `text`. A field of an f-string may hold the same quote.
fn string_len(text: &str, has_fields: bool) -> usize {
    let bytes = text.as_bytes();
    let mut fields = 0usize;
    let mut i = 1usize;
    while let Some(&byte) = bytes.get(i) {
        match byte {
            b'\\' if fields == 0 => i += 1,
            b'{' if has_fields && fields == 0 && bytes.get(i + 1) == Some(&b'{') => i += 1,
            b'{' if has_fields => fields += 1,
            b'}' => fields = fields.saturating_sub(1),
            b'"' | b'\'' if fields > 0 => {
                let inner = cut(text, i, text.len());
                i += string_len(inner, has_format_prefix(cut(text, 0, i))).max(1) - 1
            }
            q if bytes.first() == Some(&q) && fields == 0 => return i + 1,
            _ => {}
        }
        i += 1;
    }
    bytes.len()
}

/// Is the quote after `before` that of an f-string or a t-string?
fn has_format_prefix(before: &str) -> bool {
    let letters = before.bytes().rev().take_while(u8::is_ascii_alphabetic);
    letters.take(2).any(|b| b"fFtT".contains(&b))
}

/// The tokens of one logical line; `None` when its brackets do not balance.
///
/// The header of a `lambda` counts as bracketed, so that its `,`, `=` and `:` are not taken for those
/// of the statement around it.
fn tokenize(text: &str) -> Option<Vec<Tok<'_>>> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut lambdas: Vec<usize> = Vec::new();
    let mut i = 0usize;
    while i < text.len() {
        let rest = cut(text, i, text.len());
        let c = rest.chars().next()?;
        let start = i;
        if c.is_whitespace() {
            i += c.len_utf8();
            continue;
        }
        if c.is_alphabetic() || c == '_' {
            i += rest
                .find(|c: char| !c.is_alphanumeric() && c != '_')
                .unwrap_or(rest.len());
            let word = cut(text, start, i);
            let is_prefix = word.len() <= 2 && word.bytes().all(|b| b"rRbBuUfFtT".contains(&b));
            if !(is_prefix && matches!(bytes.get(i), Some(b'"' | b'\''))) {
                out.push(Tok {
                    kind: Kind::Name,
                    s: word,
                    depth,
                    pos: start,
                });
                if word == "lambda" {
                    lambdas.push(depth);
                    depth += 1;
                }
                continue;
            }
        }
        // A prefix such as `f` stands before its quote.
        let rest = cut(text, i, text.len());
        let kind = match rest.chars().next()? {
            '"' | '\'' => {
                let has_fields = has_format_prefix(cut(text, start, i));
                let len = string_len(rest, has_fields);
                // A walrus in a field binds a name, which a literal token does not show.
                if has_fields && cut(rest, 0, len).contains(":=") {
                    return None;
                }
                i += len;
                Kind::Literal
            }
            '0'..='9' => {
                i += rest
                    .find(|c: char| !c.is_alphanumeric() && c != '_' && c != '.')
                    .unwrap_or(rest.len());
                Kind::Literal
            }
            c => {
                let op = OPS.iter().find(|op| rest.starts_with(**op));
                i += op.map_or(c.len_utf8(), |op| op.len());
                Kind::Op
            }
        };
        let s = cut(text, start, i);
        if kind == Kind::Op && matches!(s, ")" | "]" | "}") {
            depth = depth.checked_sub(1)?;
        }
        out.push(Tok {
            kind,
            s,
            depth,
            pos: start,
        });
        if kind == Kind::Op && matches!(s, "(" | "[" | "{") {
            depth += 1;
        }
        if s == ":" && lambdas.last().is_some_and(|outer| outer + 1 == depth) {
            depth -= 1;
            lambdas.pop();
        }
    }
    (depth == 0).then_some(out)
}

fn is_keyword(w: &str) -> bool {
    matches!(
        w,
        "False"
            | "None"
            | "True"
            | "and"
            | "as"
            | "assert"
            | "async"
            | "await"
            | "break"
            | "class"
            | "continue"
            | "def"
            | "del"
            | "elif"
            | "else"
            | "except"
            | "finally"
            | "for"
            | "from"
            | "global"
            | "if"
            | "import"
            | "in"
            | "is"
            | "lambda"
            | "nonlocal"
            | "not"
            | "or"
            | "pass"
            | "raise"
            | "return"
            | "try"
            | "while"
            | "with"
            | "yield"
    )
}

// --- Statements --------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Block {
    If,
    Elif,
    Else,
    For,
    While,
    Try {
        /// One of the handlers catches a `NameError`.
        guarded: bool,
    },
    Except,
    /// `finally` or `with`.
    Inline,
}

#[derive(Debug)]
enum Stmt<'a> {
    Simple {
        line: usize,
        text: &'a str,
        toks: Vec<Tok<'a>>,
    },
    Block {
        line: usize,
        kind: Block,
        /// The text between the keyword and the colon.
        head: &'a str,
        toks: Vec<Tok<'a>>,
        body: Vec<Stmt<'a>>,
    },
    Def {
        line: usize,
        name: &'a str,
        jit: bool,
        params: Vec<&'a str>,
        /// Names that default values read, in the scope outside the function.
        defaults: Vec<&'a str>,
        body: Vec<Stmt<'a>>,
    },
    Class {
        line: usize,
        name: &'a str,
        /// The names that `class A[T, *Ts]` declares.
        type_params: Vec<&'a str>,
        bases: Vec<Tok<'a>>,
        body: Vec<Stmt<'a>>,
    },
}

/// The statements that are indented deeper than `parent`. `None` when the text is not plain Python.
fn parse_block<'a>(
    lines: &'a [LogicalLine],
    at: &mut usize,
    parent: Option<usize>,
    nesting: usize,
) -> Option<Vec<Stmt<'a>>> {
    if nesting > MAX_NESTING {
        return None;
    }
    let mut out = Vec::new();
    let mut jit = false;
    while let Some(ln) = lines.get(*at) {
        if parent.is_some_and(|p| ln.indent <= p) {
            break;
        }
        *at += 1;
        let text = ln.text.trim();
        if let Some(decorator) = text.strip_prefix('@') {
            jit |= is_jit_decorator(decorator.trim());
            continue;
        }
        let toks = tokenize(text)?;
        // `{{NAME}}` is a slot of a search template, and `match` binds names in its patterns.
        let slot = |w: &[Tok]| matches!(w, [a, b, c] if a.is_op("{") && b.is_op("{") && c.kind == Kind::Name);
        let ends_block = toks.last().is_some_and(|t| t.is_op(":"));
        let is_match = toks.first().is_some_and(|t| t.is_word("match"));
        if toks.windows(3).any(slot) || (ends_block && is_match) {
            return None;
        }
        let toks = match toks.first() {
            None => continue,
            Some(t)
                if t.is_word("async")
                    || (t.is_word("lazy")
                        && toks
                            .get(1)
                            .is_some_and(|n| n.is_word("import") || n.is_word("from"))) =>
            {
                after(&toks, 1).to_vec()
            }
            Some(_) => toks,
        };
        let line = ln.lineno;
        let first = toks.first()?;
        let kind = match (first.kind, first.s) {
            (Kind::Name, "if") => Some(Block::If),
            (Kind::Name, "elif") => Some(Block::Elif),
            (Kind::Name, "else") => Some(Block::Else),
            (Kind::Name, "for") => Some(Block::For),
            (Kind::Name, "while") => Some(Block::While),
            (Kind::Name, "try") => Some(Block::Try { guarded: false }),
            (Kind::Name, "except") => Some(Block::Except),
            (Kind::Name, "finally" | "with") => Some(Block::Inline),
            _ => None,
        };
        let is_def = first.is_word("def");
        let is_class = first.is_word("class");
        if kind.is_none() && !is_def && !is_class {
            out.push(Stmt::Simple { line, text, toks });
            jit = false;
            continue;
        }
        let colon = toks.iter().position(|t| t.depth == 0 && t.is_op(":"))?;
        let colon_pos = toks.get(colon)?.pos;
        let mut body = Vec::new();
        if colon + 1 < toks.len() {
            let inline = cut(text, colon_pos + 1, text.len()).trim();
            body.push(Stmt::Simple {
                line,
                text: inline,
                toks: tokenize(inline)?,
            });
        }
        body.extend(parse_block(lines, at, Some(ln.indent), nesting + 1)?);
        let head_toks = after(before(&toks, colon), 1).to_vec();
        if kind == Some(Block::Except) && catches_name_error(&head_toks) {
            let handler = |s: &&mut Stmt| {
                matches!(
                    s,
                    Stmt::Block {
                        kind: Block::Except,
                        ..
                    }
                )
            };
            if let Some(Stmt::Block {
                kind: Block::Try { guarded },
                ..
            }) = out.iter_mut().rev().find(|s| !handler(s))
            {
                *guarded = true;
            }
        }
        out.push(match kind {
            Some(kind) => Stmt::Block {
                line,
                kind,
                head: cut(text, first.pos + first.s.len(), colon_pos).trim(),
                toks: head_toks,
                body,
            },
            None if is_def => {
                let arrow = head_toks.iter().position(|t| t.is_op("->"));
                let (params, defaults) =
                    parameters(before(&head_toks, arrow.unwrap_or(head_toks.len())));
                Stmt::Def {
                    line,
                    name: head_toks.first()?.s,
                    jit,
                    params,
                    defaults,
                    body,
                }
            }
            None => {
                let generic = head_toks.get(1).is_some_and(|t| t.is_op("["));
                let end = head_toks.iter().position(|t| t.depth == 0 && t.is_op("]"));
                Stmt::Class {
                    line,
                    name: head_toks.first()?.s,
                    type_params: match end {
                        Some(end) if generic => parameters(before(&head_toks, end)).0,
                        _ => Vec::new(),
                    },
                    bases: after(&head_toks, 1).to_vec(),
                    body,
                }
            }
        });
        jit = false;
    }
    Some(out)
}

fn is_jit_decorator(text: &str) -> bool {
    let callee = text.split('(').next().unwrap_or("").trim();
    matches!(callee, "triton.jit" | "jit" | "gluon.jit")
}

/// Does the handler `except <head>:` catch a `NameError`?
fn catches_name_error(head: &[Tok]) -> bool {
    let catches = |t: &Tok| matches!(t.s, "NameError" | "Exception" | "BaseException");
    head.is_empty() || head.iter().any(catches)
}

/// The names that `name[T](a, b: T = x, *c, **d)` declares, and the names its defaults read.
fn parameters<'a>(head: &[Tok<'a>]) -> (Vec<&'a str>, Vec<&'a str>) {
    let mut names = Vec::new();
    let mut defaults = Vec::new();
    for part in head.split(|t| t.depth == 0).flat_map(split_commas) {
        let mut toks = part.iter();
        let stars = |t: &&Tok| t.is_op("*") || t.is_op("**");
        let Some(name) = toks.find(|t| !stars(t)).filter(|t| t.kind == Kind::Name) else {
            continue;
        };
        names.push(name.s);
        let equals = |t: &Tok| t.depth == name.depth && t.is_op("=");
        if let Some(eq) = part.iter().position(equals) {
            defaults.extend(uses(after(part, eq + 1)).reads);
        }
    }
    (names, defaults)
}

fn split_commas<'t, 'a>(toks: &'t [Tok<'a>]) -> Vec<&'t [Tok<'a>]> {
    let Some(base) = toks.iter().map(|t| t.depth).min() else {
        return Vec::new();
    };
    toks.split(|t| t.depth == base && t.is_op(","))
        .filter(|p| !p.is_empty())
        .collect()
}

// --- Reads and bindings of one statement -------------------------------------------------------

#[derive(Debug, Default)]
struct Uses<'a> {
    reads: Vec<&'a str>,
    binds: Vec<&'a str>,
}

/// The names that an expression reads, and the ones it binds with `:=`.
fn uses<'a>(toks: &[Tok<'a>]) -> Uses<'a> {
    let after_dot = |i: usize| {
        let last = i.checked_sub(1).and_then(|i| toks.get(i));
        last.is_some_and(|t| t.is_op("."))
    };
    // Lambda parameters and comprehension targets are visible in their expression only.
    let mut own: HashSet<&str> = HashSet::new();
    for (i, t) in toks.iter().enumerate() {
        let rest = after(toks, i + 1);
        if t.is_word("lambda") {
            let mut at_param = true;
            let header = rest.iter().take_while(|p| p.depth > t.depth);
            for p in header.filter(|p| p.depth == t.depth + 1) {
                if p.kind == Kind::Name && at_param {
                    own.insert(p.s);
                }
                at_param = matches!(p.s, "," | "*" | "**");
            }
        } else if t.is_word("for") {
            let target = rest
                .iter()
                .take_while(|p| p.depth > t.depth || !p.is_word("in"));
            own.extend(target.filter(|p| p.kind == Kind::Name).map(|p| p.s));
        }
    }
    let base = toks.iter().map(|t| t.depth).min().unwrap_or(0);
    let mut out = Uses::default();
    for (i, t) in toks.iter().enumerate() {
        if t.kind != Kind::Name || is_keyword(t.s) || after_dot(i) || own.contains(t.s) {
            continue;
        }
        match toks.get(i + 1) {
            Some(n) if n.is_op(":=") => out.binds.push(t.s),
            Some(n) if n.is_op("=") && t.depth > base => {} // a keyword argument
            _ => out.reads.push(t.s),
        }
    }
    out
}

/// The names that an assignment target binds. `x[i]` and `x.y` bind nothing and read `x` and `i`.
fn bind_target<'a>(toks: &[Tok<'a>], out: &mut Uses<'a>) {
    let toks = match toks {
        [star, rest @ ..] if star.is_op("*") => rest,
        _ => toks,
    };
    match toks {
        [] => {}
        [one] if one.kind == Kind::Name => out.binds.push(one.s),
        [open, inner @ .., close]
            if (open.is_op("(") || open.is_op("["))
                && close.depth == open.depth
                && inner.iter().all(|t| t.depth > open.depth) =>
        {
            bind_target(inner, out)
        }
        _ => {
            let parts = split_commas(toks);
            if parts.len() > 1 || toks.last().is_some_and(|t| t.is_op(",")) {
                for p in parts {
                    bind_target(p, out);
                }
            } else {
                let u = uses(toks);
                out.reads.extend(u.reads);
                out.binds.extend(u.binds);
            }
        }
    }
}

fn is_augmented(t: &Tok) -> bool {
    t.kind == Kind::Op
        && t.s.len() >= 2
        && t.s.ends_with('=')
        && !matches!(t.s, "==" | "!=" | "<=" | ">=" | ":=")
}

/// What a simple statement reads and binds.
fn effects<'a>(toks: &[Tok<'a>]) -> Uses<'a> {
    let mut out = Uses::default();
    let Some(first) = toks.first() else {
        return out;
    };
    match first.s {
        "import" | "from" => {
            let names = match toks.iter().position(|t| t.is_word("import")) {
                Some(i) => after(toks, i + 1),
                None => return out,
            };
            let names: Vec<Tok> = names
                .iter()
                .filter(|t| t.s != "(" && t.s != ")")
                .copied()
                .collect();
            for part in names.split(|t| t.is_op(",")) {
                // `a.b as c` binds c, and `a.b` binds a.
                let renamed = part.iter().position(|t| t.is_word("as")).map(|i| i + 1);
                if let Some(t) = part.get(renamed.unwrap_or(0)) {
                    out.binds.push(t.s);
                }
            }
            return out;
        }
        "global" | "nonlocal" => {
            out.binds.extend(
                after(toks, 1)
                    .iter()
                    .filter(|t| t.kind == Kind::Name)
                    .map(|t| t.s),
            );
            return out;
        }
        "del" => return out,
        "type" if matches!(toks, [_, n, eq, ..] if n.kind == Kind::Name && (eq.is_op("=") || eq.is_op("["))) =>
        {
            out.binds.extend(toks.get(1).map(|t| t.s));
            return out;
        }
        _ => {}
    }
    if let Some(i) = toks.iter().position(|t| t.depth == 0 && is_augmented(t)) {
        out = uses(after(toks, i + 1));
        out.reads.extend(uses(before(toks, i)).reads);
        bind_target(before(toks, i), &mut out);
        return out;
    }
    let mut parts: Vec<&[Tok]> = toks.split(|t| t.depth == 0 && t.is_op("=")).collect();
    let value = parts.pop().unwrap_or_default();
    let colon = |p: &[Tok]| p.iter().position(|t| t.depth == 0 && t.is_op(":"));
    if parts.is_empty() {
        // `x: T` declares a name without a value.
        match colon(value) {
            Some(i) => bind_target(before(value, i), &mut out),
            None => out = uses(value),
        }
        return out;
    }
    out = uses(value);
    for target in parts {
        bind_target(
            before(target, colon(target).unwrap_or(target.len())),
            &mut out,
        );
    }
    out
}

/// What the header of a block reads and binds: loop targets, `as` names, and walrus names.
fn head_effects<'a>(kind: Block, toks: &[Tok<'a>]) -> Uses<'a> {
    let mut out = Uses::default();
    if kind == Block::For {
        if let Some(i) = toks.iter().position(|t| t.depth == 0 && t.is_word("in")) {
            out = uses(after(toks, i + 1));
            bind_target(before(toks, i), &mut out);
            return out;
        }
    }
    let mut plain = Vec::with_capacity(toks.len());
    let mut rest = toks;
    while let Some((t, tail)) = rest.split_first() {
        rest = tail;
        if !t.is_word("as") {
            plain.push(*t);
            continue;
        }
        let ends = |p: &Tok| p.depth < t.depth || (p.depth == t.depth && p.is_op(","));
        let len = tail.iter().position(ends).unwrap_or(tail.len());
        bind_target(before(tail, len), &mut out);
        rest = after(tail, len);
    }
    let u = uses(&plain);
    out.reads.extend(u.reads);
    out.binds.extend(u.binds);
    out
}

// --- Bindings of one scope ---------------------------------------------------------------------

#[derive(Debug, Default)]
struct Bindings<'a> {
    names: HashSet<&'a str>,
    has_import: bool,
    star_import: bool,
}

/// All names that the statements bind in their own scope, in any order.
fn collect<'a>(stmts: &[Stmt<'a>], out: &mut Bindings<'a>) {
    for st in stmts {
        match st {
            Stmt::Simple { toks, .. } => {
                let first = toks.first().map_or("", |t| t.s);
                if matches!(first, "import" | "from") {
                    out.has_import = true;
                    out.star_import |= toks.last().is_some_and(|t| t.is_op("*"));
                }
                out.names.extend(effects(toks).binds);
            }
            Stmt::Block {
                kind, toks, body, ..
            } => {
                out.names.extend(head_effects(*kind, toks).binds);
                collect(body, out);
            }
            Stmt::Def { name, .. } | Stmt::Class { name, .. } => {
                out.names.insert(name);
            }
        }
    }
}

/// `global x` in a function makes x a name of the module.
fn collect_globals<'a>(stmts: &[Stmt<'a>], module: &mut Bindings<'a>) {
    for st in stmts {
        match st {
            Stmt::Simple { toks, .. } if toks.first().is_some_and(|t| t.is_word("global")) => {
                module.names.extend(effects(toks).binds);
            }
            Stmt::Simple { toks, .. } => {
                module.star_import |= toks.first().is_some_and(|t| t.is_word("from"))
                    && toks.last().is_some_and(|t| t.is_op("*"));
            }
            Stmt::Block { body, .. } | Stmt::Def { body, .. } | Stmt::Class { body, .. } => {
                collect_globals(body, module)
            }
        }
    }
}

// --- The check ---------------------------------------------------------------------------------

struct Check<'a, 'd> {
    raw_lines: &'a [&'a str],
    diags: &'d mut Vec<LintDiagnostic>,
    /// (function, name) pairs already reported.
    said: HashSet<(usize, String)>,
    /// The code runs inside a `try` that catches a `NameError`.
    guarded: bool,
}

fn is_visible(name: &str, scopes: &[HashSet<&str>]) -> bool {
    name == "_"
        || (name.starts_with("__") && name.ends_with("__"))
        || scopes.iter().any(|s| s.contains(name))
        || BUILTINS.binary_search(&name).is_ok()
}

impl<'a> Check<'a, '_> {
    /// `function` is the line of the function that holds the read, so each name is reported once there.
    fn report(&mut self, function: usize, line: usize, name: &str, why: &str) {
        if !self.said.insert((function, name.to_string())) {
            return;
        }
        // A statement may span lines: point at the first one that holds the name.
        let holds = |l: &str| {
            l.split(|c: char| !c.is_alphanumeric() && c != '_')
                .any(|w| w == name)
        };
        let at = after(self.raw_lines, line.saturating_sub(1))
            .iter()
            .position(|l| holds(l))
            .map_or(line, |i| line + i);
        self.diags.push(LintDiagnostic {
            rule_id: "KP21".into(),
            severity: Severity::Error,
            line: at,
            message: format!("undefined-name: `{name}` {why}"),
            excerpt: excerpt_of(
                self.raw_lines
                    .get(at.saturating_sub(1))
                    .copied()
                    .unwrap_or(""),
            ),
        });
    }

    fn host_reads(
        &mut self,
        function: usize,
        line: usize,
        reads: &[&str],
        scopes: &[HashSet<&str>],
    ) {
        for name in reads {
            if !self.guarded && !is_visible(name, scopes) {
                self.report(
                    function,
                    line,
                    name,
                    "is read here, and nothing in this file binds it",
                );
            }
        }
    }

    /// Python code: any binding of a visible scope counts, whatever its position.
    fn host_stmts<'s>(
        &mut self,
        stmts: &[Stmt<'s>],
        function: usize,
        scopes: &mut Vec<HashSet<&'s str>>,
    ) {
        for st in stmts {
            match st {
                Stmt::Simple { line, toks, .. } => {
                    self.host_reads(function, *line, &effects(toks).reads, scopes)
                }
                Stmt::Block {
                    line,
                    kind,
                    toks,
                    body,
                    ..
                } => {
                    self.host_reads(function, *line, &head_effects(*kind, toks).reads, scopes);
                    let outer = self.guarded;
                    self.guarded |= *kind == Block::Try { guarded: true };
                    self.host_stmts(body, function, scopes);
                    self.guarded = outer;
                }
                Stmt::Def { line, defaults, .. } => {
                    self.host_reads(function, *line, defaults, scopes);
                    self.function(st, scopes);
                }
                Stmt::Class {
                    line,
                    type_params,
                    bases,
                    body,
                    ..
                } => {
                    scopes.push(type_params.iter().copied().collect());
                    self.host_reads(function, *line, &uses(bases).reads, scopes);
                    // The defaults of a method see the names of the class; its body does not.
                    let mut own = Bindings::default();
                    collect(body, &mut own);
                    scopes.push(own.names);
                    for part in body {
                        match part {
                            Stmt::Def {
                                line: at, defaults, ..
                            } => self.host_reads(*line, *at, defaults, scopes),
                            other => self.host_stmts(std::slice::from_ref(other), *line, scopes),
                        }
                    }
                    scopes.pop();
                    for method in body {
                        self.function(method, scopes);
                    }
                    scopes.pop();
                }
            }
        }
    }

    /// The body of a function runs later than the code around it, and outside its `try`.
    fn function<'s>(&mut self, def: &Stmt<'s>, scopes: &mut Vec<HashSet<&'s str>>) {
        let Stmt::Def {
            line,
            jit,
            params,
            body,
            ..
        } = def
        else {
            return;
        };
        if *jit {
            self.jit_function(*line, params, body, scopes);
            return;
        }
        let mut own = Bindings::default();
        collect(body, &mut own);
        own.names.extend(params.iter().copied());
        let outer = std::mem::take(&mut self.guarded);
        scopes.push(own.names);
        self.host_stmts(body, *line, scopes);
        scopes.pop();
        self.guarded = outer;
    }

    /// Triton code: the compiler sees only the names that are bound on the way to the read.
    fn jit_function<'s>(
        &mut self,
        line: usize,
        params: &[&'s str],
        body: &[Stmt<'s>],
        scopes: &[HashSet<&'s str>],
    ) {
        let mut first_bound = HashMap::new();
        if !note_first_bindings(body, None, &mut first_bound) {
            return;
        }
        let mut env = Env {
            seen: params.iter().copied().collect(),
            device: HashSet::new(),
        };
        let walk = JitWalk {
            function: line,
            first_bound,
            scopes,
        };
        self.jit_block(&walk, body, &mut env);
    }

    fn jit_reads(&mut self, walk: &JitWalk, line: usize, reads: &[&str], env: &Env) {
        for name in reads {
            if env.seen.contains(name) || is_visible(name, walk.scopes) {
                continue;
            }
            let why = match walk.first_bound.get(name) {
                Some(b) if b.line >= line => format!(
                    "is read here before its first assignment at line {}",
                    b.line
                ),
                Some(Bound {
                    line: at,
                    block: Some((kw, block_line)),
                }) => format!(
                    "is first assigned at line {at}, inside the `{kw}` of line {block_line}; Triton drops such a name when the block ends, so assign it before the block"
                ),
                _ => "is read here, and nothing in this file binds it".to_string(),
            };
            self.report(walk.function, line, name, &why);
        }
    }

    /// Returns true when the block ends with `return`; Triton skips what follows in the same block.
    fn jit_block<'s>(&mut self, walk: &JitWalk, stmts: &[Stmt<'s>], env: &mut Env<'s>) -> bool {
        let mut i = 0;
        while let Some(stmt) = stmts.get(i) {
            match stmt {
                Stmt::Simple { line, text, toks } => {
                    let e = effects(toks);
                    self.jit_reads(walk, *line, &e.reads, env);
                    env.assign(text, toks, &e.binds);
                    if toks.first().is_some_and(|t| t.is_word("return")) {
                        return true;
                    }
                    i += 1;
                }
                Stmt::Block {
                    kind: Block::If, ..
                } => {
                    let len = 1 + after(stmts, i + 1)
                        .iter()
                        .take_while(|s| {
                            matches!(
                                s,
                                Stmt::Block {
                                    kind: Block::Elif | Block::Else,
                                    ..
                                }
                            )
                        })
                        .count();
                    self.jit_if(walk, before(after(stmts, i), len), env);
                    i += len;
                }
                Stmt::Block {
                    line,
                    kind,
                    toks,
                    body,
                    ..
                } => {
                    let e = head_effects(*kind, toks);
                    self.jit_reads(walk, *line, &e.reads, env);
                    let expanded = !matches!(kind, Block::For | Block::While)
                        || toks.iter().any(|t| t.is_word("static_range"));
                    let mut inner = env.clone();
                    inner.seen.extend(e.binds.iter().copied());
                    if expanded {
                        if *kind == Block::For {
                            // A later pass sees what an earlier one bound.
                            let mut all = Bindings::default();
                            collect(body, &mut all);
                            inner.seen.extend(all.names);
                            // The variable of an expanded loop is a constant, whatever it was before.
                            for name in &e.binds {
                                inner.device.remove(name);
                                env.device.remove(name);
                            }
                        }
                        self.jit_block(walk, body, &mut inner);
                        env.join(&inner);
                        env.seen.extend(inner.seen);
                    } else {
                        inner.device.extend(e.binds);
                        self.jit_block(walk, body, &mut inner);
                        env.join(&inner);
                    }
                    i += 1;
                }
                // `note_first_bindings` refused functions that hold a definition.
                Stmt::Def { .. } | Stmt::Class { .. } => i += 1,
            }
        }
        false
    }

    /// `chain` is an `if` with its `elif` and `else` blocks.
    fn jit_if<'s>(&mut self, walk: &JitWalk, chain: &[Stmt<'s>], env: &mut Env<'s>) {
        let Some((
            Stmt::Block {
                line,
                kind,
                head,
                toks,
                body,
            },
            rest,
        )) = chain.split_first()
        else {
            return;
        };
        if *kind == Block::Else {
            self.jit_block(walk, body, env);
            return;
        }
        let e = head_effects(*kind, toks);
        self.jit_reads(walk, *line, &e.reads, env);
        env.seen.extend(e.binds);
        let test = Test::of(&parse_expr(head), &env.device);
        let mut then_env = env.clone();
        let mut else_env = env.clone();
        self.jit_block(walk, body, &mut then_env);
        self.jit_if(walk, rest, &mut else_env);
        env.join(&then_env);
        env.join(&else_env);
        let both = then_env.seen.intersection(&else_env.seen).copied();
        env.seen.extend(both.collect::<Vec<_>>());
        if test.then_may_be_expanded {
            env.seen.extend(then_env.seen.iter().copied());
        }
        if test.else_may_be_expanded {
            env.seen.extend(else_env.seen.iter().copied());
        }
        let on_device = |n: &&str| {
            [&then_env, &else_env]
                .iter()
                .all(|e| !e.seen.contains(*n) || e.device.contains(*n))
        };
        let gained: Vec<&str> = then_env.device.union(&else_env.device).copied().collect();
        let known = &env.seen;
        env.device
            .extend(gained.iter().filter(|n| known.contains(*n) && on_device(n)));
    }
}

struct JitWalk<'w> {
    function: usize,
    first_bound: HashMap<&'w str, Bound>,
    scopes: &'w [HashSet<&'w str>],
}

/// Where a function binds a name first, and the innermost block around it.
struct Bound {
    line: usize,
    block: Option<(&'static str, usize)>,
}

/// Returns false when the body holds a nested definition, which Triton does not compile.
fn note_first_bindings<'a>(
    stmts: &[Stmt<'a>],
    block: Option<(&'static str, usize)>,
    out: &mut HashMap<&'a str, Bound>,
) -> bool {
    for st in stmts {
        let (line, binds, inner) = match st {
            Stmt::Simple { line, toks, .. } => (*line, effects(toks).binds, None),
            Stmt::Block {
                line,
                kind,
                toks,
                body,
                ..
            } => {
                let kw = match kind {
                    Block::If => "if",
                    Block::Elif => "elif",
                    Block::Else => "else",
                    Block::For => "for",
                    Block::While => "while",
                    Block::Try { .. } | Block::Except | Block::Inline => "with",
                };
                (
                    *line,
                    head_effects(*kind, toks).binds,
                    Some((body, (kw, *line))),
                )
            }
            Stmt::Def { .. } | Stmt::Class { .. } => return false,
        };
        for name in binds {
            let own = inner
                .as_ref()
                .filter(|(_, b)| b.0 == "for")
                .map(|(_, b)| *b);
            out.entry(name).or_insert(Bound {
                line,
                block: own.or(block),
            });
        }
        if let Some((body, header)) = inner {
            if !note_first_bindings(body, Some(header), out) {
                return false;
            }
        }
    }
    true
}

/// What the compiler knows at one point of a `@triton.jit` body.
#[derive(Debug, Clone)]
struct Env<'a> {
    /// Names that some path to this point binds.
    seen: HashSet<&'a str>,
    /// Names that hold a device value on every path. An argument is not one of them: Triton turns
    /// `None`, and an integer 1, into a constant.
    device: HashSet<&'a str>,
}

impl<'a> Env<'a> {
    fn assign(&mut self, text: &'a str, toks: &[Tok<'a>], binds: &[&'a str]) {
        let equals = |t: &&Tok| t.depth == 0 && (t.is_op("=") || is_augmented(t));
        let on_device = match toks.iter().rfind(equals) {
            Some(eq) => {
                let value = parse_expr(cut(text, eq.pos + eq.s.len(), text.len()).trim());
                is_device_value(&value, &self.device)
                    || (is_augmented(eq) && binds.iter().all(|b| self.device.contains(b)))
            }
            None => false,
        };
        for name in binds {
            self.seen.insert(name);
            if on_device && binds.len() == 1 {
                self.device.insert(name);
            } else {
                self.device.remove(name);
            }
        }
    }

    /// After a block, a name still holds a device value only if the block left it one.
    fn join(&mut self, after: &Env<'a>) {
        self.device
            .retain(|n| !after.seen.contains(n) || after.device.contains(n));
    }
}

/// How the compiler treats an `if`: an expanded branch keeps its names, a compiled one drops them.
struct Test {
    then_may_be_expanded: bool,
    else_may_be_expanded: bool,
}

impl Test {
    fn of(cond: &PyExpr, device: &HashSet<&str>) -> Self {
        match cond {
            PyExpr::Unary {
                op: UnaryOp::Not,
                expr,
            } => {
                let t = Self::of(expr, device);
                Self {
                    then_may_be_expanded: t.else_may_be_expanded,
                    else_may_be_expanded: t.then_may_be_expanded,
                }
            }
            // A constant False part of `and` selects the else branch at compile time, and a constant
            // True part of `or` the then branch. One device part rules out the other choice.
            PyExpr::BinOp {
                op: op @ (BinOp::And | BinOp::Or),
                ..
            } => {
                let mut parts = Vec::new();
                chain_parts(cond, *op, &mut parts);
                let no_device_part = !parts.iter().any(|p| is_device_value(p, device));
                let some_maybe_constant = !parts.iter().all(|p| is_device_value(p, device));
                if *op == BinOp::And {
                    Self {
                        then_may_be_expanded: no_device_part,
                        else_may_be_expanded: some_maybe_constant,
                    }
                } else {
                    Self {
                        then_may_be_expanded: some_maybe_constant,
                        else_may_be_expanded: no_device_part,
                    }
                }
            }
            other => {
                let maybe_constant = !is_device_value(other, device);
                Self {
                    then_may_be_expanded: maybe_constant,
                    else_may_be_expanded: maybe_constant,
                }
            }
        }
    }
}

/// The operands of `a and b and c`, or of the same chain with `or`.
fn chain_parts<'e>(expr: &'e PyExpr, chain: BinOp, out: &mut Vec<&'e PyExpr>) {
    match expr {
        PyExpr::BinOp { op, left, right } if *op == chain => {
            chain_parts(left, chain, out);
            chain_parts(right, chain, out);
        }
        other => out.push(other),
    }
}

/// Is this certainly a Triton tensor, whatever the arguments of the kernel are?
fn is_device_value(expr: &PyExpr, device: &HashSet<&str>) -> bool {
    let is = |e: &PyExpr| is_device_value(e, device);
    match expr {
        PyExpr::Name(n) => device.contains(n.as_str()),
        PyExpr::Unary { expr, .. } => is(expr),
        PyExpr::BinOp {
            op: BinOp::And | BinOp::Or,
            left,
            right,
        } => is(left) && is(right),
        PyExpr::BinOp { left, right, .. } => is(left) || is(right),
        PyExpr::IfExp {
            cond,
            then_expr,
            else_expr,
        } => is(cond) || (is(then_expr) && is(else_expr)),
        PyExpr::Subscript { base, .. } => is(base),
        PyExpr::Attr { base, attr } => attr == "T" && is(base),
        PyExpr::Call { func, args, .. } => match func.as_ref() {
            PyExpr::Attr { base, attr } if matches!(base.as_ref(), PyExpr::Name(n) if n == "tl") => {
                matches!(
                    attr.as_str(),
                    "program_id" | "num_programs" | "load" | "arange" | "zeros" | "full"
                ) || (attr != "constexpr" && args.iter().any(is))
            }
            PyExpr::Attr { base, .. } => is(base),
            _ => false,
        },
        _ => false,
    }
}

/// `dir(builtins)` of Python 3.9 to 3.15, sorted by byte value.
const BUILTINS: [&str; 154] = [
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "BaseException",
    "BaseExceptionGroup",
    "BlockingIOError",
    "BrokenPipeError",
    "BufferError",
    "BytesWarning",
    "ChildProcessError",
    "ConnectionAbortedError",
    "ConnectionError",
    "ConnectionRefusedError",
    "ConnectionResetError",
    "DeprecationWarning",
    "EOFError",
    "Ellipsis",
    "EncodingWarning",
    "EnvironmentError",
    "Exception",
    "ExceptionGroup",
    "False",
    "FileExistsError",
    "FileNotFoundError",
    "FloatingPointError",
    "FutureWarning",
    "GeneratorExit",
    "IOError",
    "ImportCycleError",
    "ImportError",
    "ImportWarning",
    "IndentationError",
    "IndexError",
    "InterruptedError",
    "IsADirectoryError",
    "KeyError",
    "KeyboardInterrupt",
    "LookupError",
    "MemoryError",
    "ModuleNotFoundError",
    "NameError",
    "None",
    "NotADirectoryError",
    "NotImplemented",
    "NotImplementedError",
    "OSError",
    "OverflowError",
    "PendingDeprecationWarning",
    "PermissionError",
    "ProcessLookupError",
    "PythonFinalizationError",
    "RecursionError",
    "ReferenceError",
    "ResourceWarning",
    "RuntimeError",
    "RuntimeWarning",
    "StopAsyncIteration",
    "StopIteration",
    "SyntaxError",
    "SyntaxWarning",
    "SystemError",
    "SystemExit",
    "TabError",
    "TimeoutError",
    "True",
    "TypeError",
    "UnboundLocalError",
    "UnicodeDecodeError",
    "UnicodeEncodeError",
    "UnicodeError",
    "UnicodeTranslateError",
    "UnicodeWarning",
    "UserWarning",
    "ValueError",
    "Warning",
    "WindowsError",
    "ZeroDivisionError",
    "abs",
    "aiter",
    "all",
    "anext",
    "any",
    "ascii",
    "bin",
    "bool",
    "breakpoint",
    "bytearray",
    "bytes",
    "callable",
    "chr",
    "classmethod",
    "compile",
    "complex",
    "copyright",
    "credits",
    "delattr",
    "dict",
    "dir",
    "divmod",
    "enumerate",
    "eval",
    "exec",
    "exit",
    "filter",
    "float",
    "format",
    "frozendict",
    "frozenset",
    "getattr",
    "globals",
    "hasattr",
    "hash",
    "help",
    "hex",
    "id",
    "input",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "license",
    "list",
    "locals",
    "map",
    "max",
    "memoryview",
    "min",
    "next",
    "object",
    "oct",
    "open",
    "ord",
    "pow",
    "print",
    "property",
    "quit",
    "range",
    "repr",
    "reversed",
    "round",
    "sentinel",
    "set",
    "setattr",
    "slice",
    "sorted",
    "staticmethod",
    "str",
    "sum",
    "super",
    "tuple",
    "type",
    "vars",
    "zip",
];

#[cfg(test)]
#[path = "name_scope_test.rs"]
mod name_scope_test;
