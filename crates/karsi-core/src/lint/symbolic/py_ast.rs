//! Lightweight zero-panic Python indentation + Pratt expression parser for GPU host & Triton JIT ASTs.

use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub enum PyExpr {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    NoneLit,
    Name(String),
    Tuple(Vec<PyExpr>),
    Dict(Vec<(PyExpr, PyExpr)>),
    Attr {
        base: Box<PyExpr>,
        attr: String,
    },
    Subscript {
        base: Box<PyExpr>,
        index: Box<PyExpr>,
    },
    Slice {
        lower: Option<Box<PyExpr>>,
        upper: Option<Box<PyExpr>>,
    },
    Call {
        func: Box<PyExpr>,
        args: Vec<PyExpr>,
        kwargs: Vec<(Option<String>, PyExpr)>,
        starred_mask: u64,
    },
    Unary {
        op: UnaryOp,
        expr: Box<PyExpr>,
    },
    BinOp {
        op: BinOp,
        left: Box<PyExpr>,
        right: Box<PyExpr>,
    },
    IfExp {
        cond: Box<PyExpr>,
        then_expr: Box<PyExpr>,
        else_expr: Box<PyExpr>,
    },
    Lambda {
        body: Box<PyExpr>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Invert,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    FloorDiv,
    Div,
    Mod,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    NotEq,
    Lt,
    LtE,
    Gt,
    GtE,
    And,
    Or,
}

#[derive(Debug, Clone)]
pub enum AssignTarget {
    Name(String),
    SelfAttr(String),
    /// Element names in source order. `*rest` keeps its star, because a starred target makes the
    /// number of unpacked values unknown.
    Tuple(Vec<String>),
    Other,
}

#[derive(Debug, Clone)]
pub enum PyStmt {
    Assign {
        line: usize,
        target: AssignTarget,
        value: PyExpr,
    },
    AugAssign {
        line: usize,
        target: String,
        op: BinOp,
        value: PyExpr,
    },
    Return {
        line: usize,
        value: Option<PyExpr>,
    },
    Raise {
        line: usize,
    },
    Assert {
        line: usize,
        test: PyExpr,
        raw_test: String,
    },
    If {
        line: usize,
        cond: PyExpr,
        then_body: Vec<PyStmt>,
        else_body: Vec<PyStmt>,
    },
    For {
        line: usize,
        var: String,
        iter: PyExpr,
        body: Vec<PyStmt>,
    },
    While {
        line: usize,
        cond: PyExpr,
        body: Vec<PyStmt>,
    },
    Expr {
        line: usize,
        expr: PyExpr,
    },
}

#[derive(Debug, Clone)]
pub struct PyFunc {
    pub name: String,
    pub line: usize,
    pub params: Vec<String>,
    pub defaults: Vec<Option<PyExpr>>,
    pub vararg: Option<String>,
    pub decorators: Vec<String>,
    pub is_triton_jit: bool,
    pub has_input_guard: bool,
    pub has_config_pruner: bool,
    pub tensor_params: BTreeSet<String>,
    pub constexpr_params: BTreeSet<String>,
    pub i64_params: BTreeSet<String>,
    pub autotune_defaults: BTreeMap<String, i64>,
    pub autotune_configs: Vec<(BTreeMap<String, i64>, i64)>,
    pub body: Vec<PyStmt>,
}

#[derive(Debug, Clone, Default)]
pub struct PyModule {
    pub global_consts: BTreeMap<String, i64>,
    pub jit_funcs: BTreeMap<String, PyFunc>,
    pub funcs: BTreeMap<String, PyFunc>,
    pub methods: BTreeMap<String, PyFunc>,
    pub classes: Vec<String>,
}

/// One statement or block header on one line: comments and docstrings removed, brackets joined.
#[derive(Debug, Clone)]
pub(super) struct LogicalLine {
    pub(super) lineno: usize,
    pub(super) indent: usize,
    pub(super) text: String,
}

pub fn parse_python_module(source: &str) -> PyModule {
    let lines = build_logical_lines(source);
    let mut module = PyModule::default();
    let mut idx = 0usize;
    let mut decorators: Vec<String> = Vec::new();

    while idx < lines.len() {
        let ln = &lines[idx];
        let trimmed = ln.text.trim();
        if trimmed.is_empty() {
            idx += 1;
            continue;
        }
        if let Some(dec) = trimmed.strip_prefix('@') {
            decorators.push(dec.trim().to_string());
            idx += 1;
            continue;
        }
        if trimmed.starts_with("def ") {
            let mut nested = Vec::new();
            let (fdef, next_i) = parse_function_def(
                &lines,
                idx,
                &decorators,
                &module.global_consts,
                &mut nested,
                0,
            );
            decorators.clear();
            for nf in nested {
                if nf.is_triton_jit {
                    module.jit_funcs.entry(nf.name.clone()).or_insert(nf);
                } else {
                    module.funcs.entry(nf.name.clone()).or_insert(nf);
                }
            }
            if fdef.is_triton_jit {
                module.jit_funcs.insert(fdef.name.clone(), fdef);
            } else {
                module.funcs.insert(fdef.name.clone(), fdef);
            }
            idx = next_i;
            continue;
        }
        if let Some(after_cls) = trimmed.strip_prefix("class ") {
            decorators.clear();
            let cls_name = after_cls
                .split(['(', ':'])
                .next()
                .unwrap_or("")
                .trim()
                .to_string();
            let cls_indent = ln.indent;
            if !cls_name.is_empty() {
                module.classes.push(cls_name.clone());
            }
            idx += 1;
            let mut m_decs: Vec<String> = Vec::new();
            while idx < lines.len() && lines[idx].indent > cls_indent {
                let mt = lines[idx].text.trim();
                if let Some(d) = mt.strip_prefix('@') {
                    m_decs.push(d.trim().to_string());
                    idx += 1;
                    continue;
                }
                if mt.starts_with("def ") {
                    let mut nested = Vec::new();
                    let (mdef, next_i) = parse_function_def(
                        &lines,
                        idx,
                        &m_decs,
                        &module.global_consts,
                        &mut nested,
                        0,
                    );
                    m_decs.clear();
                    for nf in nested {
                        if nf.is_triton_jit {
                            module.jit_funcs.entry(nf.name.clone()).or_insert(nf);
                        } else {
                            module.funcs.entry(nf.name.clone()).or_insert(nf);
                        }
                    }
                    if mdef.is_triton_jit {
                        module
                            .jit_funcs
                            .entry(mdef.name.clone())
                            .or_insert_with(|| mdef.clone());
                    }
                    module
                        .methods
                        .insert(format!("{cls_name}.{}", mdef.name), mdef);
                    idx = next_i;
                    continue;
                }
                m_decs.clear();
                idx += 1;
            }
            continue;
        }
        decorators.clear();
        if ln.indent == 0 {
            if let Some(PyStmt::Assign {
                target: AssignTarget::Name(nm),
                value,
                ..
            }) = parse_single_stmt(trimmed, ln.lineno)
            {
                if let Some(v) = eval_const_i64(&value, &module.global_consts) {
                    module.global_consts.insert(nm, v);
                }
            }
        }
        idx += 1;
    }
    module
}

pub(super) fn build_logical_lines(source: &str) -> Vec<LogicalLine> {
    let mut out = Vec::with_capacity(source.len() / 36 + 8);
    let mut buf = String::new();
    let mut line_clean = String::with_capacity(160);
    let mut start_line = 1usize;
    let mut start_indent = 0usize;
    let mut depth: i32 = 0;
    let mut in_triple: Option<&'static str> = None;
    let mut in_quote: Option<char> = None;
    let mut escaped = false;

    for (raw_idx, raw) in source.lines().enumerate() {
        let lineno = raw_idx + 1;
        // Fast path: plain single-line code with no quotes, `#`, `\`, or `;` and depth == 0.
        if depth == 0
            && in_triple.is_none()
            && buf.is_empty()
            && !raw.bytes().any(|b| {
                matches!(
                    b,
                    b'#' | b'"' | b'\'' | b'\\' | b';' | b'(' | b')' | b'[' | b']' | b'{' | b'}'
                )
            })
        {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let indent = raw
                    .bytes()
                    .take_while(|&b| b == b' ' || b == b'\t')
                    .map(|b| if b == b'\t' { 4 } else { 1 })
                    .sum();
                out.push(LogicalLine {
                    lineno,
                    indent,
                    text: trimmed.to_string(),
                });
            }
            continue;
        }

        line_clean.clear();
        let mut chars = raw.char_indices().peekable();
        // A backslash at the end of the line continues a string; without one the string is over.
        if !std::mem::take(&mut escaped) {
            in_quote = None;
        }

        while let Some((bi, ch)) = chars.next() {
            if let Some(tq) = in_triple {
                if ch == '\\' {
                    chars.next();
                } else if raw[bi..].starts_with(tq) {
                    chars.next();
                    chars.next();
                    in_triple = None;
                }
                continue;
            }
            if let Some(q) = in_quote {
                line_clean.push(ch);
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == q {
                    in_quote = None;
                }
                continue;
            }
            if raw[bi..].starts_with("\"\"\"") {
                in_triple = Some("\"\"\"");
                chars.next();
                chars.next();
                if buf.is_empty() && line_clean.trim().is_empty() {
                    // docstring
                } else {
                    line_clean.push_str("\"\"");
                }
                continue;
            }
            if raw[bi..].starts_with("'''") {
                in_triple = Some("'''");
                chars.next();
                chars.next();
                if !(buf.is_empty() && line_clean.trim().is_empty()) {
                    line_clean.push_str("\"\"");
                }
                continue;
            }
            if ch == '#' {
                break;
            }
            if ch == '"' || ch == '\'' {
                in_quote = Some(ch);
                line_clean.push(ch);
                continue;
            }
            if matches!(ch, '(' | '[' | '{') {
                depth += 1;
            } else if matches!(ch, ')' | ']' | '}') {
                depth = (depth - 1).max(0);
            }
            line_clean.push(ch);
        }

        let trimmed_end = line_clean.trim_end();
        let has_bs = trimmed_end.ends_with('\\');
        let content = if has_bs {
            &trimmed_end[..trimmed_end.len() - 1]
        } else {
            trimmed_end
        };

        if buf.is_empty() {
            if content.trim().is_empty() {
                continue;
            }
            start_line = lineno;
            start_indent = raw
                .bytes()
                .take_while(|&b| b == b' ' || b == b'\t')
                .map(|b| if b == b'\t' { 4 } else { 1 })
                .sum();
            buf.push_str(content.trim());
        } else {
            buf.push(' ');
            buf.push_str(content.trim());
        }

        if depth == 0 && !has_bs && in_triple.is_none() {
            if !buf.contains(';') {
                let full = std::mem::take(&mut buf);
                if !full.is_empty() {
                    out.push(LogicalLine {
                        lineno: start_line,
                        indent: start_indent,
                        text: full,
                    });
                }
            } else {
                let full = std::mem::take(&mut buf);
                // `if c: a; b` holds both statements in its block, so they go below the header.
                let (rest, indent) = match split_one_line_block(&full) {
                    Some((header, body)) => {
                        out.push(LogicalLine {
                            lineno: start_line,
                            indent: start_indent,
                            text: header.to_string(),
                        });
                        (body, start_indent + 1)
                    }
                    None => (full.as_str(), start_indent),
                };
                for part in split_top_level(rest, ';') {
                    let p = part.trim();
                    if !p.is_empty() {
                        out.push(LogicalLine {
                            lineno: start_line,
                            indent,
                            text: p.to_string(),
                        });
                    }
                }
            }
        }
    }
    if !buf.trim().is_empty() {
        out.push(LogicalLine {
            lineno: start_line,
            indent: start_indent,
            text: buf,
        });
    }
    out
}

fn parse_function_def(
    lines: &[LogicalLine],
    idx: usize,
    decorators: &[String],
    global_consts: &BTreeMap<String, i64>,
    nested_funcs: &mut Vec<PyFunc>,
    block_depth: usize,
) -> (PyFunc, usize) {
    let hdr = lines[idx].text.trim();
    let fn_indent = lines[idx].indent;
    let lineno = lines[idx].lineno;
    let after_def = hdr.strip_prefix("def ").unwrap_or(hdr).trim();
    let open_p = after_def.find('(').unwrap_or(after_def.len());
    let name = after_def[..open_p].trim().to_string();
    let close_p = find_matching_delim(after_def, open_p, '(', ')').unwrap_or(after_def.len());
    let params_str = if open_p < close_p {
        &after_def[open_p + 1..close_p]
    } else {
        ""
    };

    let mut params = Vec::new();
    let mut defaults = Vec::new();
    let mut tensor_params = BTreeSet::new();
    let mut constexpr_params = BTreeSet::new();
    let mut i64_params = BTreeSet::new();
    let mut vararg = None;
    for raw_p in split_top_level(params_str, ',') {
        let p = raw_p.trim();
        if p.is_empty() || p == "*" || p == "/" || p.starts_with("**") {
            continue;
        }
        if let Some(va) = p.strip_prefix('*') {
            let vname = va.split(':').next().unwrap_or("").trim();
            if !vname.is_empty() {
                vararg = Some(vname.to_string());
            }
            continue;
        }
        let (lhs, def_expr) = if let Some((l, r)) = split_once_top_level(p, '=') {
            (l, Some(parse_expr(r.trim())))
        } else {
            (p, None)
        };
        let mut lhs_parts = lhs.splitn(2, ':');
        let pname = lhs_parts.next().unwrap_or("").trim().to_string();
        let ann = lhs_parts.next().unwrap_or("").trim();
        if !pname.is_empty() {
            if ann.contains("Tensor") && !ann.contains("None") {
                tensor_params.insert(pname.clone());
            }
            if ann.contains("constexpr") {
                constexpr_params.insert(pname.clone());
            }
            if ann.contains("int64") || ann.contains("uint64") {
                i64_params.insert(pname.clone());
            }
            params.push(pname);
            defaults.push(def_expr);
        }
    }

    let is_triton_jit = decorators.iter().any(|d| {
        let dt = d.trim();
        !dt.contains("torch.jit")
            && (dt.contains("triton.jit")
                || dt.contains("gluon.jit")
                || dt.contains("triton.autotune")
                || dt.contains("triton.heuristics")
                || dt == "jit"
                || dt.starts_with("jit(")
                || dt.starts_with("autotune(")
                || dt.starts_with("heuristics("))
    });
    let has_input_guard = decorators
        .iter()
        .any(|d| d.contains("input_guard") || d.contains("contiguous"));
    let has_config_pruner = decorators.iter().any(|d| {
        d.contains("prune_configs_by")
            || d.contains("early_config_prune")
            || d.contains("check_shared_mem")
    });
    let mut autotune_defaults = BTreeMap::new();
    let mut autotune_configs = Vec::new();
    for dec in decorators {
        if dec.contains("Config") {
            extract_autotune_config_consts(
                dec,
                global_consts,
                &mut autotune_defaults,
                &mut autotune_configs,
            );
        }
    }

    // Handle single-line `def foo(x): return x`
    let mut body = Vec::new();
    if close_p < after_def.len() {
        if let Some(colon_pos) = after_def[close_p..].find(':') {
            let inline_stmt = after_def[close_p + colon_pos + 1..].trim();
            if !inline_stmt.is_empty() {
                if let Some(st) = parse_single_stmt(inline_stmt, lineno) {
                    body.push(st);
                }
                return (
                    PyFunc {
                        name,
                        line: lineno,
                        params,
                        defaults,
                        vararg,
                        decorators: decorators.to_vec(),
                        is_triton_jit,
                        has_input_guard,
                        has_config_pruner,
                        tensor_params,
                        constexpr_params,
                        i64_params,
                        autotune_defaults,
                        autotune_configs,
                        body,
                    },
                    idx + 1,
                );
            }
        }
    }

    let (parsed_body, next_idx) = parse_stmt_block(
        lines,
        idx + 1,
        fn_indent,
        global_consts,
        nested_funcs,
        block_depth + 1,
    );
    (
        PyFunc {
            name,
            line: lineno,
            params,
            defaults,
            vararg,
            decorators: decorators.to_vec(),
            is_triton_jit,
            has_input_guard,
            has_config_pruner,
            tensor_params,
            constexpr_params,
            i64_params,
            autotune_defaults,
            autotune_configs,
            body: parsed_body,
        },
        next_idx,
    )
}

fn extract_autotune_config_consts(
    dec: &str,
    global_consts: &BTreeMap<String, i64>,
    out: &mut BTreeMap<String, i64>,
    all_cfgs: &mut Vec<(BTreeMap<String, i64>, i64)>,
) {
    let mut search_pos = 0usize;
    while let Some(rel) = dec[search_pos..].find("Config") {
        let cfg_start = search_pos + rel;
        let tail = &dec[cfg_start..];
        let Some(open_p) = tail.find('(') else {
            break;
        };
        let Some(close_p) = find_matching_delim(tail, open_p, '(', ')') else {
            break;
        };
        let call_inner = &tail[open_p + 1..close_p];
        let mut cfg_map = BTreeMap::new();
        let mut stages = 2i64;
        if let Some(brace_open) = call_inner.find('{') {
            if let Some(brace_close) = find_matching_delim(call_inner, brace_open, '{', '}') {
                let dict_inner = &call_inner[brace_open + 1..brace_close];
                for entry in split_top_level(dict_inner, ',') {
                    if let Some((k, v)) = split_once_top_level(entry, ':') {
                        let key = k.trim().trim_matches(['"', '\'']);
                        if !key.is_empty() {
                            let expr = parse_expr(v.trim());
                            if let Some(iv) = eval_const_i64(&expr, global_consts) {
                                out.entry(key.to_string()).or_insert(iv);
                                cfg_map.insert(key.to_string(), iv);
                            }
                        }
                    }
                }
                let after_dict = &call_inner[brace_close + 1..];
                for kw_part in split_top_level(after_dict, ',') {
                    if let Some((k, v)) = split_once_top_level(kw_part, '=') {
                        if k.trim() == "num_stages" {
                            let expr = parse_expr(v.trim());
                            if let Some(sv) = eval_const_i64(&expr, global_consts) {
                                stages = sv;
                            }
                        }
                    }
                }
            }
        }
        if !cfg_map.is_empty() {
            all_cfgs.push((cfg_map, stages));
        }
        search_pos = cfg_start + close_p + 1;
    }
}

fn parse_stmt_block(
    lines: &[LogicalLine],
    mut idx: usize,
    parent_indent: usize,
    global_consts: &BTreeMap<String, i64>,
    nested_funcs: &mut Vec<PyFunc>,
    block_depth: usize,
) -> (Vec<PyStmt>, usize) {
    let mut stmts = Vec::new();
    if block_depth > 20 {
        while idx < lines.len() && lines[idx].indent > parent_indent {
            idx += 1;
        }
        return (stmts, idx);
    }
    let mut local_decs: Vec<String> = Vec::new();
    while idx < lines.len() {
        let ln = &lines[idx];
        if ln.indent <= parent_indent {
            break;
        }
        let t = ln.text.trim();
        let line_no = ln.lineno;
        let cur_indent = ln.indent;

        if let Some(dec) = t.strip_prefix('@') {
            local_decs.push(dec.trim().to_string());
            idx += 1;
            continue;
        }
        if t.starts_with("class ") {
            local_decs.clear();
            idx += 1;
            continue;
        }
        if t.starts_with("def ") {
            let (nf, next_i) = parse_function_def(
                lines,
                idx,
                &local_decs,
                global_consts,
                nested_funcs,
                block_depth + 1,
            );
            local_decs.clear();
            nested_funcs.push(nf);
            idx = next_i;
            continue;
        }
        local_decs.clear();
        if let Some(rest) = strip_kw_prefix(t, "if") {
            let (st, next_i) = parse_if_chain(
                lines,
                idx,
                cur_indent,
                rest,
                global_consts,
                nested_funcs,
                block_depth + 1,
            );
            stmts.push(st);
            idx = next_i;
            continue;
        }
        if let Some(rest) = strip_kw_prefix(t, "for") {
            if let Some((header, inline_b)) = split_colon_header(rest) {
                if let Some((var_part, iter_part)) = split_kw_in(header) {
                    let var = var_part.trim().to_string();
                    let iter = parse_expr(iter_part.trim());
                    let (body, next_i) = if !inline_b.is_empty() {
                        (
                            parse_single_stmt(inline_b, line_no).into_iter().collect(),
                            idx + 1,
                        )
                    } else {
                        parse_stmt_block(
                            lines,
                            idx + 1,
                            cur_indent,
                            global_consts,
                            nested_funcs,
                            block_depth + 1,
                        )
                    };
                    stmts.push(PyStmt::For {
                        line: line_no,
                        var,
                        iter,
                        body,
                    });
                    idx = next_i;
                    continue;
                }
            }
        }
        if let Some(rest) = strip_kw_prefix(t, "while") {
            if let Some((header, inline_b)) = split_colon_header(rest) {
                let cond = parse_expr(header.trim());
                let (body, next_i) = if !inline_b.is_empty() {
                    (
                        parse_single_stmt(inline_b, line_no).into_iter().collect(),
                        idx + 1,
                    )
                } else {
                    parse_stmt_block(
                        lines,
                        idx + 1,
                        cur_indent,
                        global_consts,
                        nested_funcs,
                        block_depth + 1,
                    )
                };
                stmts.push(PyStmt::While {
                    line: line_no,
                    cond,
                    body,
                });
                idx = next_i;
                continue;
            }
        }
        if strip_kw_prefix(t, "with").is_some() || strip_kw_prefix(t, "try").is_some() {
            let (sub, next_i) = parse_stmt_block(
                lines,
                idx + 1,
                cur_indent,
                global_consts,
                nested_funcs,
                block_depth + 1,
            );
            stmts.extend(sub);
            idx = next_i;
            continue;
        }
        if strip_kw_prefix(t, "except").is_some() || strip_kw_prefix(t, "finally").is_some() {
            let (_, next_i) = parse_stmt_block(
                lines,
                idx + 1,
                cur_indent,
                global_consts,
                nested_funcs,
                block_depth + 1,
            );
            idx = next_i;
            continue;
        }

        if let Some(st) = parse_single_stmt(t, line_no) {
            stmts.push(st);
        }
        idx += 1;
    }
    (stmts, idx)
}

fn parse_if_chain(
    lines: &[LogicalLine],
    idx: usize,
    if_indent: usize,
    cond_and_tail: &str,
    global_consts: &BTreeMap<String, i64>,
    nested_funcs: &mut Vec<PyFunc>,
    block_depth: usize,
) -> (PyStmt, usize) {
    let line_no = lines[idx].lineno;
    let (cond_str, inline_then) = split_colon_header(cond_and_tail).unwrap_or((cond_and_tail, ""));
    let cond = parse_expr(cond_str.trim());
    let (then_body, mut next_i) = if !inline_then.is_empty() {
        (
            parse_single_stmt(inline_then, line_no)
                .into_iter()
                .collect(),
            idx + 1,
        )
    } else {
        parse_stmt_block(
            lines,
            idx + 1,
            if_indent,
            global_consts,
            nested_funcs,
            block_depth + 1,
        )
    };

    let mut else_body = Vec::new();
    if next_i < lines.len() && lines[next_i].indent == if_indent && block_depth <= 20 {
        let nt = lines[next_i].text.trim();
        if let Some(elif_rest) = strip_kw_prefix(nt, "elif") {
            let (elif_stmt, after_elif) = parse_if_chain(
                lines,
                next_i,
                if_indent,
                elif_rest,
                global_consts,
                nested_funcs,
                block_depth + 1,
            );
            else_body.push(elif_stmt);
            next_i = after_elif;
        } else if let Some(else_rest) = strip_kw_prefix(nt, "else") {
            let (_, inline_else) = split_colon_header(else_rest).unwrap_or(("", ""));
            if !inline_else.is_empty() {
                if let Some(st) = parse_single_stmt(inline_else, lines[next_i].lineno) {
                    else_body.push(st);
                }
                next_i += 1;
            } else {
                let (eb, after_else) = parse_stmt_block(
                    lines,
                    next_i + 1,
                    if_indent,
                    global_consts,
                    nested_funcs,
                    block_depth + 1,
                );
                else_body = eb;
                next_i = after_else;
            }
        }
    }
    (
        PyStmt::If {
            line: line_no,
            cond,
            then_body,
            else_body,
        },
        next_i,
    )
}

fn parse_single_stmt(t: &str, line: usize) -> Option<PyStmt> {
    let t = t.trim();
    if t.is_empty() || t == "pass" || t == "continue" || t == "break" {
        return None;
    }
    if t.starts_with("import ") || t.starts_with("from ") {
        return None;
    }
    if t == "return" {
        return Some(PyStmt::Return { line, value: None });
    }
    if let Some(rv) = strip_kw_prefix(t, "return") {
        let v = rv.trim();
        return Some(PyStmt::Return {
            line,
            value: if v.is_empty() {
                None
            } else {
                Some(parse_tuple_or_expr(v))
            },
        });
    }
    if t == "raise" || strip_kw_prefix(t, "raise").is_some() {
        return Some(PyStmt::Raise { line });
    }
    if let Some(av) = strip_kw_prefix(t, "assert") {
        let (test_part, _) = split_once_top_level(av, ',').unwrap_or((av, ""));
        let raw_test = test_part.trim().to_string();
        return Some(PyStmt::Assert {
            line,
            test: parse_expr(&raw_test),
            raw_test,
        });
    }

    // Augmented assignment: +=, -=, *=, //=, %=
    for (op_s, bop) in [
        ("//=", BinOp::FloorDiv),
        ("+=", BinOp::Add),
        ("-=", BinOp::Sub),
        ("*=", BinOp::Mul),
        ("%=", BinOp::Mod),
        ("|=", BinOp::BitOr),
        ("&=", BinOp::BitAnd),
    ] {
        if let Some((lhs, rhs)) = split_aug_assign_top_level(t, op_s) {
            let target = lhs.trim();
            if is_simple_ident(target) {
                return Some(PyStmt::AugAssign {
                    line,
                    target: target.to_string(),
                    op: bop,
                    value: parse_expr(rhs.trim()),
                });
            }
        }
    }

    // Assignment (excluding ==, !=, <=, >=)
    if let Some((lhs, rhs)) = split_assign_top_level(t) {
        let lhs_clean = strip_type_annotation_top_level(lhs.trim());
        let target = parse_assign_target(lhs_clean);
        return Some(PyStmt::Assign {
            line,
            target,
            value: parse_tuple_or_expr(rhs.trim()),
        });
    }

    Some(PyStmt::Expr {
        line,
        expr: parse_expr(t),
    })
}

fn parse_assign_target(lhs: &str) -> AssignTarget {
    let s = lhs
        .trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .trim();
    if s.contains(',') {
        let parts: Vec<String> = split_top_level(s, ',')
            .into_iter()
            .map(|p| p.split_whitespace().collect::<String>())
            .filter(|p| !p.is_empty())
            .collect();
        return AssignTarget::Tuple(parts);
    }
    if let Some(attr) = s.strip_prefix("self.") {
        if is_simple_ident(attr) {
            return AssignTarget::SelfAttr(attr.to_string());
        }
    }
    if is_simple_ident(s) {
        return AssignTarget::Name(s.to_string());
    }
    AssignTarget::Other
}

pub fn eval_const_i64(expr: &PyExpr, env: &BTreeMap<String, i64>) -> Option<i64> {
    match expr {
        PyExpr::Int(v) => Some(*v),
        PyExpr::Name(nm) => env.get(nm).copied(),
        PyExpr::Unary {
            op: UnaryOp::Neg,
            expr: sub,
        } => eval_const_i64(sub, env).map(i64::wrapping_neg),
        PyExpr::Call { func, args, .. } => {
            if let PyExpr::Attr { attr, .. } = func.as_ref() {
                if attr == "constexpr" && !args.is_empty() {
                    return eval_const_i64(&args[0], env);
                }
            }
            None
        }
        PyExpr::BinOp { op, left, right } => {
            let l = eval_const_i64(left, env)?;
            let r = eval_const_i64(right, env)?;
            match op {
                BinOp::Add => Some(l.saturating_add(r)),
                BinOp::Sub => Some(l.saturating_sub(r)),
                BinOp::Mul => Some(l.saturating_mul(r)),
                BinOp::FloorDiv if r != 0 => Some(l.div_euclid(r)),
                BinOp::Mod if r != 0 => Some(l.rem_euclid(r)),
                BinOp::Shl if (0..63).contains(&r) => Some(l << r),
                BinOp::Shr if (0..63).contains(&r) => Some(l >> r),
                _ => None,
            }
        }
        _ => None,
    }
}

const MAX_EXPR_DEPTH: usize = 36;

pub fn parse_tuple_or_expr(s: &str) -> PyExpr {
    parse_tuple_or_expr_d(s, 0)
}

fn parse_tuple_or_expr_d(s: &str, d: usize) -> PyExpr {
    if d >= MAX_EXPR_DEPTH || s.len() > 8192 {
        return PyExpr::NoneLit;
    }
    let trimmed = s.trim();
    if !trimmed.contains(',') {
        return parse_expr_d(trimmed, d + 1);
    }
    let parts = split_top_level(trimmed, ',');
    if parts.len() > 1 {
        if parts.len() > 64 {
            return PyExpr::NoneLit;
        }
        let elts = parts
            .into_iter()
            .filter(|p| !p.trim().is_empty())
            .map(|p| parse_expr_d(p.trim(), d + 1))
            .collect();
        PyExpr::Tuple(elts)
    } else {
        parse_expr_d(trimmed, d + 1)
    }
}

pub fn parse_expr(s: &str) -> PyExpr {
    parse_expr_d(s, 0)
}

fn parse_expr_d(s: &str, d: usize) -> PyExpr {
    let t = s.trim();
    if t.is_empty() || d >= MAX_EXPR_DEPTH || t.len() > 8192 {
        return PyExpr::NoneLit;
    }
    // O(1) leaf fast-path: ~65% of AST nodes are simple identifiers, booleans, or integer literals.
    let b0 = t.as_bytes()[0];
    if b0.is_ascii_digit() && t.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(v) = t.parse::<i64>() {
            return PyExpr::Int(v);
        }
    }
    if (b0.is_ascii_alphabetic() || b0 == b'_') && is_simple_ident(t) {
        return match t {
            "True" => PyExpr::Bool(true),
            "False" => PyExpr::Bool(false),
            "None" => PyExpr::NoneLit,
            _ => PyExpr::Name(t.to_string()),
        };
    }
    if b0 == b'l' {
        if let Some(after_lam) = strip_kw_prefix(t, "lambda") {
            if let Some((_, body)) = split_once_top_level(after_lam, ':') {
                return PyExpr::Lambda {
                    body: Box::new(parse_tuple_or_expr_d(body.trim(), d + 1)),
                };
            }
        }
    }
    // Ternary `a if cond else b` at top level (guarded by O(1)/SIMD substring precheck)
    if t.contains("if") && t.contains("else") {
        if let Some((then_s, cond_s, else_s)) = split_ternary_top_level(t) {
            return PyExpr::IfExp {
                cond: Box::new(parse_expr_d(cond_s, d + 1)),
                then_expr: Box::new(parse_expr_d(then_s, d + 1)),
                else_expr: Box::new(parse_expr_d(else_s, d + 1)),
            };
        }
    }
    // Boolean `or`, `and`, `not`
    if t.contains("or") {
        if let Some((l, r)) = split_word_op_top_level(t, "or") {
            return PyExpr::BinOp {
                op: BinOp::Or,
                left: Box::new(parse_expr_d(l, d + 1)),
                right: Box::new(parse_expr_d(r, d + 1)),
            };
        }
    }
    if t.contains("and") {
        if let Some((l, r)) = split_word_op_top_level(t, "and") {
            return PyExpr::BinOp {
                op: BinOp::And,
                left: Box::new(parse_expr_d(l, d + 1)),
                right: Box::new(parse_expr_d(r, d + 1)),
            };
        }
    }
    if b0 == b'n' {
        if let Some(sub) = strip_kw_prefix(t, "not") {
            return PyExpr::Unary {
                op: UnaryOp::Not,
                expr: Box::new(parse_expr_d(sub, d + 1)),
            };
        }
    }

    // Single-pass top-level symbolic binary operator scanner across all 7 precedence levels:
    //   prec 1 (comparison, leftmost): ==, !=, <=, >=, <, >
    //   prec 2..7 (left-associative, rightmost): |, ^, &, << >>, + -, // * / %
    if let Some((idx, len, bop)) = find_lowest_prec_sym_binop(t) {
        return PyExpr::BinOp {
            op: bop,
            left: Box::new(parse_expr_d(t[..idx].trim(), d + 1)),
            right: Box::new(parse_expr_d(t[idx + len..].trim(), d + 1)),
        };
    }

    // Unary - ~ +
    if let Some(rest) = t.strip_prefix('-') {
        return PyExpr::Unary {
            op: UnaryOp::Neg,
            expr: Box::new(parse_expr_d(rest, d + 1)),
        };
    }
    if let Some(rest) = t.strip_prefix('~') {
        return PyExpr::Unary {
            op: UnaryOp::Invert,
            expr: Box::new(parse_expr_d(rest, d + 1)),
        };
    }
    if let Some(rest) = t.strip_prefix('+') {
        return parse_expr_d(rest, d + 1);
    }

    parse_postfix_d(t, d + 1)
}

fn parse_postfix_d(t: &str, d: usize) -> PyExpr {
    let t = t.trim();
    if d >= MAX_EXPR_DEPTH || t.is_empty() {
        return PyExpr::NoneLit;
    }
    // Peel rightmost `.attr`, `(...)`, `[...]` from primary atom
    let bytes = t.as_bytes();
    let last = bytes[bytes.len() - 1];
    if last == b')' {
        if let Some(open) = rfind_matching_open(t, '(', ')') {
            if open == 0 {
                let inner = &t[1..t.len() - 1];
                let parts = split_top_level(inner, ',');
                if parts.len() > 1 || inner.trim_end().ends_with(',') {
                    if parts.len() > 64 {
                        return PyExpr::NoneLit;
                    }
                    let elts = parts
                        .into_iter()
                        .filter(|p| !p.trim().is_empty())
                        .map(|p| parse_expr_d(p.trim(), d + 1))
                        .collect();
                    return PyExpr::Tuple(elts);
                }
                return parse_expr_d(inner, d + 1);
            }
            let func_expr = parse_postfix_d(&t[..open], d + 1);
            let args_inner = &t[open + 1..t.len() - 1];
            let (args, kwargs, starred_mask) = parse_call_args_d(args_inner, d + 1);
            return PyExpr::Call {
                func: Box::new(func_expr),
                args,
                kwargs,
                starred_mask,
            };
        }
    } else if last == b']' {
        if let Some(open) = rfind_matching_open(t, '[', ']') {
            if open == 0 {
                let inner = &t[1..t.len() - 1];
                let parts = split_top_level(inner, ',');
                if parts.len() > 64 {
                    return PyExpr::NoneLit;
                }
                let elts = parts
                    .into_iter()
                    .filter(|p| !p.trim().is_empty())
                    .map(|p| parse_expr_d(p.trim(), d + 1))
                    .collect();
                return PyExpr::Tuple(elts);
            }
            let base_expr = parse_postfix_d(&t[..open], d + 1);
            let sub_inner = t[open + 1..t.len() - 1].trim();
            let idx_expr = if let Some((lo, hi)) = split_once_top_level(sub_inner, ':') {
                let hi_part = split_once_top_level(hi, ':').map_or(hi, |(h, _)| h);
                PyExpr::Slice {
                    lower: if lo.trim().is_empty() {
                        None
                    } else {
                        Some(Box::new(parse_expr_d(lo.trim(), d + 1)))
                    },
                    upper: if hi_part.trim().is_empty() {
                        None
                    } else {
                        Some(Box::new(parse_expr_d(hi_part.trim(), d + 1)))
                    },
                }
            } else {
                parse_tuple_or_expr_d(sub_inner, d + 1)
            };
            return PyExpr::Subscript {
                base: Box::new(base_expr),
                index: Box::new(idx_expr),
            };
        }
    } else if last == b'}' {
        if let Some(open) = rfind_matching_open(t, '{', '}') {
            if open == 0 {
                let inner = &t[1..t.len() - 1];
                let entries = split_top_level(inner, ',');
                if entries.len() > 64 {
                    return PyExpr::NoneLit;
                }
                let mut pairs = Vec::new();
                for ent in entries {
                    if let Some((k, v)) = split_once_top_level(ent, ':') {
                        pairs.push((parse_expr_d(k.trim(), d + 1), parse_expr_d(v.trim(), d + 1)));
                    }
                }
                return PyExpr::Dict(pairs);
            }
        }
    }

    // Trailing attribute `.ident` (not float literal `1.0`)
    if let Some(dot_pos) = rfind_top_level_dot(t) {
        let lhs = t[..dot_pos].trim();
        let rhs = t[dot_pos + 1..].trim();
        if !lhs.is_empty() && is_simple_ident(rhs) && !lhs.bytes().all(|b| b.is_ascii_digit()) {
            return PyExpr::Attr {
                base: Box::new(parse_postfix_d(lhs, d + 1)),
                attr: rhs.to_string(),
            };
        }
    }

    parse_atom(t)
}

type ParsedCallArgs = (Vec<PyExpr>, Vec<(Option<String>, PyExpr)>, u64);

fn parse_call_args_d(s: &str, d: usize) -> ParsedCallArgs {
    let mut args = Vec::new();
    let mut kwargs = Vec::new();
    let mut starred_mask = 0u64;
    let st = s.trim();
    if st.is_empty() {
        return (args, kwargs, starred_mask);
    }
    if !st.contains(',') {
        push_single_call_arg(st, d, &mut args, &mut kwargs, &mut starred_mask);
        return (args, kwargs, starred_mask);
    }
    let parts = split_top_level(st, ',');
    if parts.len() > 64 {
        return (args, kwargs, starred_mask);
    }
    for raw in parts {
        let a = raw.trim();
        if !a.is_empty() {
            push_single_call_arg(a, d, &mut args, &mut kwargs, &mut starred_mask);
        }
    }
    (args, kwargs, starred_mask)
}

fn push_single_call_arg(
    a: &str,
    d: usize,
    args: &mut Vec<PyExpr>,
    kwargs: &mut Vec<(Option<String>, PyExpr)>,
    starred_mask: &mut u64,
) {
    if let Some(dict_star) = a.strip_prefix("**") {
        kwargs.push((None, parse_expr_d(dict_star.trim(), d + 1)));
    } else if let Some(pos_star) = a.strip_prefix('*') {
        let idx = args.len();
        if idx < 64 {
            *starred_mask |= 1u64 << idx;
        }
        args.push(parse_expr_d(pos_star.trim(), d + 1));
    } else if a.contains('=') {
        if let Some((k, v)) = split_kwarg_top_level(a) {
            kwargs.push((Some(k.trim().to_string()), parse_expr_d(v.trim(), d + 1)));
        } else {
            args.push(parse_expr_d(a, d + 1));
        }
    } else {
        args.push(parse_expr_d(a, d + 1));
    }
}

fn parse_atom(t: &str) -> PyExpr {
    match t {
        "True" => return PyExpr::Bool(true),
        "False" => return PyExpr::Bool(false),
        "None" => return PyExpr::NoneLit,
        _ => {}
    }
    let bytes = t.as_bytes();
    if bytes.is_empty() {
        return PyExpr::NoneLit;
    }
    if (t.starts_with('"') && t.ends_with('"') || t.starts_with('\'') && t.ends_with('\''))
        && t.len() >= 2
    {
        return PyExpr::Str(t[1..t.len() - 1].to_string());
    }
    if bytes[0].is_ascii_digit() || bytes[0] == b'.' {
        let clean_cow: std::borrow::Cow<'_, str> = if t.contains('_') {
            std::borrow::Cow::Owned(t.replace('_', ""))
        } else {
            std::borrow::Cow::Borrowed(t)
        };
        let clean_num = clean_cow.as_ref();
        if let Some(hex) = clean_num
            .strip_prefix("0x")
            .or_else(|| clean_num.strip_prefix("0X"))
        {
            if let Ok(v) = i64::from_str_radix(hex, 16) {
                return PyExpr::Int(v);
            }
        }
        if let Ok(v) = clean_num.parse::<i64>() {
            return PyExpr::Int(v);
        }
        if let Ok(fv) = clean_num.parse::<f64>() {
            return PyExpr::Float(fv);
        }
    }
    PyExpr::Name(t.to_string())
}

// --- Zero-panic top-level token scan helpers ---

fn is_simple_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn strip_kw_prefix<'a>(s: &'a str, kw: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(kw)?;
    let next = rest.chars().next()?;
    if next.is_ascii_alphanumeric() || next == '_' {
        None
    } else {
        Some(rest.trim_start())
    }
}

fn scan_top_level<T>(s: &str, mut f: impl FnMut(usize, &str) -> Option<T>) -> Option<T> {
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut esc = false;
    for (i, ch) in s.char_indices() {
        if let Some(q) = quote {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        if ch == '"' || ch == '\'' {
            quote = Some(ch);
            continue;
        }
        if matches!(ch, '(' | '[' | '{') {
            depth += 1;
            continue;
        }
        if matches!(ch, ')' | ']' | '}') {
            depth = (depth - 1).max(0);
            continue;
        }
        if depth == 0 {
            if let Some(res) = f(i, &s[i..]) {
                return Some(res);
            }
        }
    }
    None
}

pub fn split_top_level(s: &str, sep: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut last = 0usize;
    let _ = scan_top_level::<()>(s, |i, tail| {
        if tail.starts_with(sep) {
            parts.push(&s[last..i]);
            last = i + sep.len_utf8();
        }
        None
    });
    parts.push(&s[last..]);
    parts
}

fn split_once_top_level(s: &str, sep: char) -> Option<(&str, &str)> {
    scan_top_level(s, |i, tail| {
        if tail.starts_with(sep) {
            Some((&s[..i], &s[i + sep.len_utf8()..]))
        } else {
            None
        }
    })
}

/// Splits `if c: a; b` into the header with its colon and the statements after it.
fn split_one_line_block(s: &str) -> Option<(&str, &str)> {
    const OPENERS: [&str; 12] = [
        "if", "elif", "else", "for", "while", "try", "except", "finally", "with", "def", "class",
        "async",
    ];
    OPENERS.iter().find_map(|kw| strip_kw_prefix(s, kw))?;
    let (header, _) = split_once_top_level(s, ':')?;
    let (header, body) = s.split_at_checked(header.len() + 1)?;
    (!body.trim().is_empty()).then_some((header, body))
}

fn split_colon_header(s: &str) -> Option<(&str, &str)> {
    split_once_top_level(s, ':').map(|(a, b)| (a.trim(), b.trim()))
}

fn split_kw_in(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    scan_top_level(s, |i, tail| {
        if tail.starts_with("in")
            && i > 0
            && bytes[i - 1].is_ascii_whitespace()
            && tail.as_bytes().get(2).is_some_and(u8::is_ascii_whitespace)
        {
            Some((&s[..i], &s[i + 2..]))
        } else {
            None
        }
    })
}

fn split_aug_assign_top_level<'a>(s: &'a str, op: &str) -> Option<(&'a str, &'a str)> {
    scan_top_level(s, |i, tail| {
        if tail.starts_with(op) {
            Some((&s[..i], &s[i + op.len()..]))
        } else {
            None
        }
    })
}

fn split_assign_top_level(s: &str) -> Option<(&str, &str)> {
    let b = s.as_bytes();
    scan_top_level(s, |i, tail| {
        if tail.starts_with('=')
            && !tail.starts_with("==")
            && (i == 0 || !matches!(b[i - 1], b'!' | b'<' | b'>' | b'='))
        {
            Some((&s[..i], &s[i + 1..]))
        } else {
            None
        }
    })
}

fn split_kwarg_top_level(s: &str) -> Option<(&str, &str)> {
    let (k, v) = split_assign_top_level(s)?;
    if is_simple_ident(k.trim()) {
        Some((k, v))
    } else {
        None
    }
}

fn strip_type_annotation_top_level(lhs: &str) -> &str {
    split_once_top_level(lhs, ':').map_or(lhs, |(name, _)| name.trim())
}

fn split_ternary_top_level(s: &str) -> Option<(&str, &str, &str)> {
    let bytes = s.as_bytes();
    let if_pos = scan_top_level(s, |i, tail| {
        if tail.starts_with("if")
            && i > 0
            && bytes[i - 1].is_ascii_whitespace()
            && tail
                .as_bytes()
                .get(2)
                .is_some_and(|b| b.is_ascii_whitespace() || *b == b'(')
        {
            Some(i)
        } else {
            None
        }
    })?;
    let after_if = &s[if_pos + 2..];
    let af_bytes = after_if.as_bytes();
    let else_rel = scan_top_level(after_if, |i, tail| {
        if tail.starts_with("else")
            && i > 0
            && (af_bytes[i - 1].is_ascii_whitespace() || af_bytes[i - 1] == b')')
            && tail
                .as_bytes()
                .get(4)
                .is_some_and(|b| b.is_ascii_whitespace() || *b == b'(')
        {
            Some(i)
        } else {
            None
        }
    })?;
    Some((
        s[..if_pos].trim(),
        after_if[..else_rel].trim(),
        after_if[else_rel + 4..].trim(),
    ))
}

fn split_word_op_top_level<'a>(s: &'a str, kw: &str) -> Option<(&'a str, &'a str)> {
    let bytes = s.as_bytes();
    let klen = kw.len();
    let mut found = None;
    let _ = scan_top_level::<()>(s, |i, tail| {
        if tail.starts_with(kw)
            && i > 0
            && (bytes[i - 1].is_ascii_whitespace() || bytes[i - 1] == b')')
            && tail
                .as_bytes()
                .get(klen)
                .is_some_and(|b| b.is_ascii_whitespace() || *b == b'(')
        {
            found = Some(i);
        }
        None
    });
    let idx = found?;
    Some((s[..idx].trim(), s[idx + klen..].trim()))
}

/// Single-pass byte scanner finding the lowest-precedence top-level symbolic binary operator.
fn find_lowest_prec_sym_binop(s: &str) -> Option<(usize, usize, BinOp)> {
    let b = s.as_bytes();
    let n = b.len();
    let mut depth = 0i32;
    let mut quote: u8 = 0;
    let mut esc = false;
    let mut prev_non_ws: u8 = 0;
    // `(prec, byte_idx, tok_len, BinOp)` — lower `prec` binds looser (splits first).
    let mut best: Option<(u8, usize, usize, BinOp)> = None;
    let mut i = 0usize;

    while i < n {
        let ch = b[i];
        if quote != 0 {
            if esc {
                esc = false;
            } else if ch == b'\\' {
                esc = true;
            } else if ch == quote {
                quote = 0;
            }
            i += 1;
            continue;
        }
        if ch == b'"' || ch == b'\'' {
            quote = ch;
            prev_non_ws = ch;
            i += 1;
            continue;
        }
        if matches!(ch, b'(' | b'[' | b'{') {
            depth += 1;
            prev_non_ws = ch;
            i += 1;
            continue;
        }
        if matches!(ch, b')' | b']' | b'}') {
            depth = (depth - 1).max(0);
            prev_non_ws = ch;
            i += 1;
            continue;
        }
        if depth == 0 {
            let next = if i + 1 < n { b[i + 1] } else { 0 };
            let mut cand: Option<(u8, usize, BinOp)> = None;
            match ch {
                b'=' if next == b'=' => cand = Some((1, 2, BinOp::Eq)),
                b'!' if next == b'=' => cand = Some((1, 2, BinOp::NotEq)),
                b'<' if next == b'=' => cand = Some((1, 2, BinOp::LtE)),
                b'>' if next == b'=' => cand = Some((1, 2, BinOp::GtE)),
                b'<' if next == b'<' => {
                    if i > 0 {
                        cand = Some((5, 2, BinOp::Shl));
                    } else {
                        prev_non_ws = b'<';
                        i += 2;
                        continue;
                    }
                }
                b'>' if next == b'>' => {
                    if i > 0 {
                        cand = Some((5, 2, BinOp::Shr));
                    } else {
                        prev_non_ws = b'>';
                        i += 2;
                        continue;
                    }
                }
                b'<' => cand = Some((1, 1, BinOp::Lt)),
                b'>' if i == 0 || b[i - 1] != b'-' => cand = Some((1, 1, BinOp::Gt)),
                b'|' if i > 0 => cand = Some((2, 1, BinOp::BitOr)),
                b'^' if i > 0 => cand = Some((3, 1, BinOp::BitXor)),
                b'&' if i > 0 => cand = Some((4, 1, BinOp::BitAnd)),
                b'+' | b'-' if i > 0 => {
                    let is_sci =
                        matches!(b[i - 1], b'e' | b'E') && i >= 2 && b[i - 2].is_ascii_digit();
                    let is_unary = matches!(
                        prev_non_ws,
                        0 | b'+'
                            | b'-'
                            | b'*'
                            | b'/'
                            | b'%'
                            | b'<'
                            | b'>'
                            | b'='
                            | b'&'
                            | b'|'
                            | b'^'
                            | b'~'
                            | b','
                            | b':'
                    );
                    if !is_sci && !is_unary {
                        cand = Some((6, 1, if ch == b'+' { BinOp::Add } else { BinOp::Sub }));
                    }
                }
                b'/' if next == b'/' => {
                    if i > 0 {
                        cand = Some((7, 2, BinOp::FloorDiv));
                    } else {
                        prev_non_ws = b'/';
                        i += 2;
                        continue;
                    }
                }
                b'*' if next == b'*' => {
                    // Ignore `**` power operator so `*` does not split `a ** b`.
                    prev_non_ws = b'*';
                    i += 2;
                    continue;
                }
                b'*' if i > 0 => cand = Some((7, 1, BinOp::Mul)),
                b'/' if i > 0 => cand = Some((7, 1, BinOp::Div)),
                b'%' if i > 0 => cand = Some((7, 1, BinOp::Mod)),
                _ => {}
            }
            if let Some((prec, len, bop)) = cand {
                let take = match best {
                    None => true,
                    Some((bp, _, _, _)) if prec < bp => true,
                    // Comparisons (prec 1) take leftmost; arithmetic/bitwise (prec >= 2) are left-associative so split at rightmost.
                    Some((bp, _, _, _)) if prec == bp && prec >= 2 => true,
                    _ => false,
                };
                if take {
                    best = Some((prec, i, len, bop));
                }
                prev_non_ws = b[i + len - 1];
                i += len;
                continue;
            }
        }
        if !ch.is_ascii_whitespace() {
            prev_non_ws = ch;
        }
        i += 1;
    }
    best.map(|(_, idx, len, op)| (idx, len, op))
}

fn find_matching_delim(s: &str, open_idx: usize, open_ch: char, close_ch: char) -> Option<usize> {
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut esc = false;
    for (rel, ch) in s.get(open_idx..)?.char_indices() {
        if let Some(q) = quote {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        if ch == '"' || ch == '\'' {
            quote = Some(ch);
        } else if ch == open_ch {
            depth += 1;
        } else if ch == close_ch {
            depth -= 1;
            if depth == 0 {
                return Some(open_idx + rel);
            }
        }
    }
    None
}

fn rfind_matching_open(s: &str, open_ch: char, close_ch: char) -> Option<usize> {
    let b = s.as_bytes();
    // Zero-allocation O(arg_len) backward scan when no quote characters appear in `s`.
    if !b.contains(&b'"') && !b.contains(&b'\'') {
        let ob = open_ch as u8;
        let cb = close_ch as u8;
        let mut depth = 0i32;
        let mut idx = b.len();
        while idx > 0 {
            idx -= 1;
            let ch = b[idx];
            if ch == cb {
                depth += 1;
            } else if ch == ob {
                depth -= 1;
                if depth == 0 {
                    return Some(idx);
                }
            }
        }
        return None;
    }
    let mut depth = 0i32;
    let mut open_at_zero = None;
    let mut quote: Option<char> = None;
    let mut esc = false;
    let mut last_pair = None;
    for (i, ch) in s.char_indices() {
        if let Some(q) = quote {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        if ch == '"' || ch == '\'' {
            quote = Some(ch);
        } else if ch == open_ch {
            if depth == 0 {
                open_at_zero = Some(i);
            }
            depth += 1;
        } else if ch == close_ch && depth > 0 {
            depth -= 1;
            if depth == 0 && i + ch.len_utf8() == s.len() {
                last_pair = open_at_zero;
            }
        }
    }
    last_pair
}

fn rfind_top_level_dot(s: &str) -> Option<usize> {
    let mut last = None;
    let _ = scan_top_level::<()>(s, |i, tail| {
        if tail.starts_with('.') {
            last = Some(i);
        }
        None
    });
    last
}
