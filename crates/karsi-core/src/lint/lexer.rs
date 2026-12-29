use regex::Regex;
use std::collections::{BTreeMap, BTreeSet};

/// Splits a stripped Python line segment at top-level `;` (paren/bracket/brace depth 0).
fn split_top_level_semicolons(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0isize;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = (depth - 1).max(0),
            ';' if depth == 0 => {
                let seg = s[start..idx].trim();
                if !seg.is_empty() {
                    out.push(seg);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

/// Finds the byte index of the top-level `:` that closes a Python `def ...:` header, if present.
fn find_def_header_colon(s: &str) -> Option<usize> {
    let mut depth = 0isize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = (depth - 1).max(0),
            ':' if depth == 0 => return Some(idx),
            _ => {}
        }
    }
    None
}

/// Finds a top-level assignment operator (`=`, `+=`, `-=`, `*=`, `/=`) excluding `==`, `!=`, `<=`, `>=`, `:=`
/// and keyword arguments (which live at paren depth > 0). Returns `(lhs, rhs, is_plain_assign)`.
fn split_top_level_assign(stmt: &str) -> Option<(&str, &str, bool)> {
    let bytes = stmt.as_bytes();
    let mut depth = 0isize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = (depth - 1).max(0),
            b'=' if depth == 0 => {
                let prev = if i > 0 { bytes[i - 1] } else { 0 };
                let next = if i + 1 < bytes.len() { bytes[i + 1] } else { 0 };
                if next == b'=' || matches!(prev, b'=' | b'!' | b'<' | b'>' | b':') {
                    i += if next == b'=' { 2 } else { 1 };
                    continue;
                }
                if matches!(prev, b'+' | b'-' | b'*' | b'/' | b'|' | b'&' | b'^') {
                    let lhs = stmt[..i - 1].trim();
                    let rhs = stmt[i + 1..].trim();
                    if !lhs.is_empty() && !rhs.is_empty() {
                        return Some((lhs, rhs, false));
                    }
                } else {
                    let lhs = stmt[..i].trim();
                    let rhs = stmt[i + 1..].trim();
                    if !lhs.is_empty() && !rhs.is_empty() {
                        return Some((lhs, rhs, true));
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Computes which 1-based physical line numbers carry a KP21 delegation/host-matmul Error:
/// - every match inside a `@triton.jit` function body;
/// - every match whose value flows (directly, via local variables, `out=`, `.copy_()`,
///   `self.<attr>`, or helper functions) into a `return` of `run`, `forward`, or `__call__`,
///   or a top-level alias binding `run = ...` / `forward = ...`.
pub(super) fn compute_kp21_error_lines(
    code_lines: &[(usize, String)],
    re_def: &Regex,
    re_import_stmt: &Regex,
    re_deleg: &Regex,
    re_host_matmul: &Regex,
) -> BTreeSet<usize> {
    #[derive(Clone)]
    struct LogicalLine {
        indent: usize,
        pieces: Vec<(usize, String)>,
    }

    fn indent_width(s: &str) -> usize {
        let mut w = 0usize;
        for ch in s.chars() {
            match ch {
                ' ' => w += 1,
                '\t' => w += 4,
                _ => break,
            }
        }
        w
    }

    // 1. Group physical lines into logical Python lines across open (), [], {} and trailing `\`.
    let mut logical: Vec<LogicalLine> = Vec::new();
    let mut cur_indent = 0usize;
    let mut cur_pieces: Vec<(usize, String)> = Vec::new();
    let mut depth = 0isize;
    let mut bs_cont = false;
    for (lineno, raw_code) in code_lines {
        let trimmed_end = raw_code.trim_end();
        if trimmed_end.trim().is_empty() && depth == 0 && !bs_cont {
            continue;
        }
        let has_bs = trimmed_end.ends_with('\\');
        let piece = if has_bs {
            &trimmed_end[..trimmed_end.len() - 1]
        } else {
            trimmed_end
        };
        if cur_pieces.is_empty() {
            cur_indent = indent_width(raw_code);
        }
        for ch in piece.chars() {
            match ch {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth = (depth - 1).max(0),
                _ => {}
            }
        }
        cur_pieces.push((*lineno, piece.to_string()));
        bs_cont = has_bs;
        if depth == 0 && !bs_cont {
            logical.push(LogicalLine {
                indent: cur_indent,
                pieces: std::mem::take(&mut cur_pieces),
            });
        }
    }
    if !cur_pieces.is_empty() {
        logical.push(LogicalLine {
            indent: cur_indent,
            pieces: cur_pieces,
        });
    }

    #[derive(Clone)]
    struct PyStmt {
        text: String,
        deleg_lines: BTreeSet<usize>,
    }
    #[derive(Clone)]
    struct PyFn {
        name: String,
        is_jit: bool,
        indent: usize,
        params: BTreeSet<String>,
        stmts: Vec<PyStmt>,
    }

    let extract_def_params = |header: &str| -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let Some(open_p) = header.find('(') else {
            return out;
        };
        let mut depth = 0isize;
        let mut close_p = None;
        for (idx, ch) in header[open_p..].char_indices() {
            match ch {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => {
                    depth -= 1;
                    if depth == 0 && ch == ')' {
                        close_p = Some(open_p + idx);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(end_p) = close_p else {
            return out;
        };
        let inner = &header[open_p + 1..end_p];
        let mut cur = String::new();
        let mut d = 0isize;
        for ch in inner.chars() {
            match ch {
                '(' | '[' | '{' => {
                    d += 1;
                    cur.push(ch);
                }
                ')' | ']' | '}' => {
                    d = (d - 1).max(0);
                    cur.push(ch);
                }
                ',' if d == 0 => {
                    let seg = cur.trim().trim_start_matches('*');
                    let name = seg.split([':', '=']).next().unwrap_or("").trim();
                    if !name.is_empty() && name != "self" && name != "/" {
                        out.insert(name.to_string());
                    }
                    cur.clear();
                }
                _ => cur.push(ch),
            }
        }
        let seg = cur.trim().trim_start_matches('*');
        let name = seg.split([':', '=']).next().unwrap_or("").trim();
        if !name.is_empty() && name != "self" && name != "/" {
            out.insert(name.to_string());
        }
        out
    };

    let line_has_deleg = |piece: &str| -> bool {
        let t = piece.trim();
        !re_import_stmt.is_match(piece)
            && (re_deleg.is_match(piece) || (!t.starts_with('@') && re_host_matmul.is_match(piece)))
    };

    // 2. Partition logical lines into top-level and function bodies by indentation.
    let mut fns: Vec<PyFn> = Vec::new();
    let mut top_stmts: Vec<PyStmt> = Vec::new();
    let mut scope_stack: Vec<usize> = Vec::new(); // indices into `fns`
    let mut pending_jit = false;
    let mut pending_dec_indent: Option<usize> = None;

    for ll in &logical {
        let joined = ll
            .pieces
            .iter()
            .map(|(_, p)| p.trim())
            .collect::<Vec<_>>()
            .join(" ");
        let trimmed = joined.trim();
        if trimmed.is_empty() {
            continue;
        }
        while let Some(&top_idx) = scope_stack.last() {
            if ll.indent <= fns[top_idx].indent {
                scope_stack.pop();
            } else {
                break;
            }
        }
        if trimmed.starts_with('@') {
            if pending_dec_indent != Some(ll.indent) {
                pending_jit = false;
                pending_dec_indent = Some(ll.indent);
            }
            if trimmed.starts_with("@triton.jit") {
                pending_jit = true;
            }
            // A decorator itself could still hold an illegal expression, record if non-jit.
            continue;
        }
        let is_jit_here = pending_jit && pending_dec_indent == Some(ll.indent);
        pending_jit = false;
        pending_dec_indent = None;

        if let Some(caps) = re_def.captures(&joined) {
            let fn_name = caps[1].to_string();
            let fn_idx = fns.len();
            let params = extract_def_params(&joined);
            fns.push(PyFn {
                name: fn_name,
                is_jit: is_jit_here,
                indent: ll.indent,
                params,
                stmts: Vec::new(),
            });
            scope_stack.push(fn_idx);

            // Handle single-line body after `def foo(...): ...`
            if let Some(colon_idx) = find_def_header_colon(&joined) {
                let inline_body = joined[colon_idx + 1..].trim();
                if !inline_body.is_empty() {
                    let mut all_deleg = BTreeSet::new();
                    for (ln, p) in &ll.pieces {
                        if line_has_deleg(p) {
                            all_deleg.insert(*ln);
                        }
                    }
                    for sub in split_top_level_semicolons(inline_body) {
                        let sub_has = line_has_deleg(sub);
                        fns[fn_idx].stmts.push(PyStmt {
                            text: sub.to_string(),
                            deleg_lines: if sub_has {
                                all_deleg.clone()
                            } else {
                                BTreeSet::new()
                            },
                        });
                    }
                }
            }
            continue;
        }

        let mut line_deleg = BTreeSet::new();
        for (ln, p) in &ll.pieces {
            if line_has_deleg(p) {
                line_deleg.insert(*ln);
            }
        }
        let subs = split_top_level_semicolons(&joined);
        let multi_sub = subs.len() > 1;
        for sub in subs {
            let sub_deleg = if !multi_sub || line_has_deleg(sub) {
                line_deleg.clone()
            } else {
                BTreeSet::new()
            };
            let st = PyStmt {
                text: sub.to_string(),
                deleg_lines: sub_deleg,
            };
            if let Some(&cur_fn) = scope_stack.last() {
                fns[cur_fn].stmts.push(st);
            } else {
                top_stmts.push(st);
            }
        }
    }

    let mut error_lines = BTreeSet::new();
    let mut jit_names = BTreeSet::new();
    for f in &fns {
        if f.is_jit {
            jit_names.insert(f.name.clone());
            for st in &f.stmts {
                error_lines.extend(st.deleg_lines.iter().copied());
            }
        }
    }

    let re_ident = Regex::new(r"\b([A-Za-z_][A-Za-z0-9_]*)\b").unwrap();
    let re_self_attr = Regex::new(r"\bself\.([A-Za-z_][A-Za-z0-9_]*)\b").unwrap();
    let re_call = Regex::new(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(").unwrap();
    let re_out_kw = Regex::new(r"\bout\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\b").unwrap();
    let re_copy_inplace =
        Regex::new(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\.copy_\s*\((.*)\)\s*$").unwrap();

    let is_jit_launch = |stmt: &str| -> bool {
        for jn in &jit_names {
            if let Some(pos) = stmt.find(jn.as_str()) {
                let before_ok = pos == 0
                    || !stmt.as_bytes()[pos - 1].is_ascii_alphanumeric()
                        && stmt.as_bytes()[pos - 1] != b'_';
                let after = stmt[pos + jn.len()..].trim_start();
                if before_ok
                    && (after.starts_with('[')
                        || after.starts_with(".run(")
                        || after.starts_with(".run "))
                {
                    return true;
                }
            }
        }
        false
    };

    // Strip bracketed index expressions (`a[idx]` -> `a`) when extracting assignment targets.
    let strip_brackets = |lhs: &str| -> String {
        let mut out = String::with_capacity(lhs.len());
        let mut d = 0isize;
        for ch in lhs.chars() {
            match ch {
                '[' => d += 1,
                ']' => d = (d - 1).max(0),
                _ if d == 0 => out.push(ch),
                _ => {}
            }
        }
        out
    };

    let mut fn_ret_taint: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let mut self_attr_taint: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();

    for _pass in 0..4 {
        for f in &fns {
            if f.is_jit {
                continue;
            }
            let mut var_taint: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
            let mut in_place_mutated: BTreeSet<String> = BTreeSet::new();
            let is_entry = matches!(f.name.as_str(), "run" | "forward" | "__call__");

            for st in &f.stmts {
                let t = st.text.trim();
                if is_jit_launch(t) && st.deleg_lines.is_empty() {
                    continue;
                }
                let eval_expr = |expr: &str,
                                 direct: &BTreeSet<usize>,
                                 vt: &BTreeMap<String, BTreeSet<usize>>,
                                 sat: &BTreeMap<String, BTreeSet<usize>>,
                                 frt: &BTreeMap<String, BTreeSet<usize>>|
                 -> BTreeSet<usize> {
                    let mut acc = if line_has_deleg(expr) {
                        direct.clone()
                    } else {
                        BTreeSet::new()
                    };
                    for caps in re_self_attr.captures_iter(expr) {
                        if let Some(lines) = sat.get(&caps[1]) {
                            acc.extend(lines.iter().copied());
                        }
                    }
                    for caps in re_call.captures_iter(expr) {
                        if let Some(lines) = frt.get(&caps[1]) {
                            acc.extend(lines.iter().copied());
                        }
                    }
                    for caps in re_ident.captures_iter(expr) {
                        if let Some(lines) = vt.get(&caps[1]) {
                            acc.extend(lines.iter().copied());
                        }
                    }
                    acc
                };

                if t.starts_with("return ") || t.starts_with("return(") || t.starts_with("return\t")
                {
                    let ret_expr = t["return".len()..].trim();
                    let taint = eval_expr(
                        ret_expr,
                        &st.deleg_lines,
                        &var_taint,
                        &self_attr_taint,
                        &fn_ret_taint,
                    );
                    if !taint.is_empty() {
                        fn_ret_taint
                            .entry(f.name.clone())
                            .or_default()
                            .extend(taint.iter().copied());
                        if is_entry {
                            error_lines.extend(taint);
                        }
                    }
                    continue;
                }

                if !st.deleg_lines.is_empty() {
                    for caps in re_out_kw.captures_iter(t) {
                        let dst = caps[1].to_string();
                        in_place_mutated.insert(dst.clone());
                        var_taint
                            .entry(dst)
                            .or_default()
                            .extend(st.deleg_lines.iter().copied());
                    }
                }

                if let Some(caps) = re_copy_inplace.captures(t) {
                    let dst = caps[1].to_string();
                    let arg_taint = eval_expr(
                        &caps[2],
                        &st.deleg_lines,
                        &var_taint,
                        &self_attr_taint,
                        &fn_ret_taint,
                    );
                    if !arg_taint.is_empty() {
                        in_place_mutated.insert(dst.clone());
                        var_taint.entry(dst).or_default().extend(arg_taint);
                    }
                    continue;
                }

                if let Some((lhs, rhs, plain)) = split_top_level_assign(t) {
                    let rhs_taint = eval_expr(
                        rhs,
                        &st.deleg_lines,
                        &var_taint,
                        &self_attr_taint,
                        &fn_ret_taint,
                    );
                    for caps in re_self_attr.captures_iter(lhs) {
                        let attr = caps[1].to_string();
                        if !rhs_taint.is_empty() {
                            self_attr_taint
                                .entry(attr)
                                .or_default()
                                .extend(rhs_taint.iter().copied());
                        }
                    }
                    let cleaned_lhs = strip_brackets(lhs);
                    let had_bracket = cleaned_lhs.len() != lhs.len();
                    for caps in re_ident.captures_iter(&cleaned_lhs) {
                        let id = &caps[1];
                        if id == "self" {
                            continue;
                        }
                        if !rhs_taint.is_empty() {
                            if had_bracket {
                                in_place_mutated.insert(id.to_string());
                            }
                            var_taint
                                .entry(id.to_string())
                                .or_default()
                                .extend(rhs_taint.iter().copied());
                        } else if plain && !had_bracket && !cleaned_lhs.contains('.') {
                            var_taint.remove(id);
                            in_place_mutated.remove(id);
                        }
                    }
                }
            }

            if is_entry {
                for p in &f.params {
                    if in_place_mutated.contains(p) {
                        if let Some(lines) = var_taint.get(p) {
                            error_lines.extend(lines.iter().copied());
                        }
                    }
                }
            }
        }
    }

    // Top-level alias check: `run = torch.matmul` or `forward = _fake_helper`.
    for st in &top_stmts {
        if let Some((lhs, rhs, _)) = split_top_level_assign(st.text.trim()) {
            let binds_entry = re_ident
                .captures_iter(lhs)
                .any(|c| matches!(&c[1], "run" | "forward" | "__call__"));
            if binds_entry {
                if !st.deleg_lines.is_empty() {
                    error_lines.extend(st.deleg_lines.iter().copied());
                }
                for caps in re_ident.captures_iter(rhs) {
                    if let Some(lines) = fn_ret_taint.get(&caps[1]) {
                        error_lines.extend(lines.iter().copied());
                    }
                }
            }
        }
    }

    error_lines
}

/// Stateful lexer-based comment and string literal stripper preserving line numbers.
/// Replaces string literal bodies with `""` so `#` inside strings never truncates
/// trailing code (e.g. `x = "#"; import subprocess`), and removes `#`, `//`, and
/// `/* ... */` comments outside strings.
pub fn strip_comments_and_strings(source: &str) -> Vec<(usize, String)> {
    strip_comments_and_strings_for_lang(source, false)
}

/// Language-aware comment and string literal stripper preserving line numbers.
/// When `c_like` is true, `#` is preserved so C/C++/CUDA/MACA/HIP preprocessor
/// directives (`#include`, `#pragma`) remain visible to static lint rules.
pub fn strip_comments_and_strings_for_lang(source: &str, c_like: bool) -> Vec<(usize, String)> {
    let chars: Vec<char> = source.chars().collect();
    let len = chars.len();
    let mut i = 0usize;
    let mut lineno = 1usize;
    let mut cur = String::new();
    let mut out: Vec<(usize, String)> = Vec::new();

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum State {
        Code,
        LineComment,
        BlockComment,
        Str {
            quote: char,
            triple: bool,
            raw: bool,
        },
    }
    let mut state = State::Code;

    while i < len {
        let ch = chars[i];
        let next = if i + 1 < len { chars[i + 1] } else { '\0' };
        let next2 = if i + 2 < len { chars[i + 2] } else { '\0' };

        match state {
            State::Code => {
                if ch == '\n' {
                    out.push((lineno, std::mem::take(&mut cur)));
                    lineno += 1;
                    i += 1;
                } else if c_like && ch == '\\' && (next == '\n' || (next == '\r' && next2 == '\n'))
                {
                    // Splice C preprocessor line continuations so `sys\` + newline + `tem(` cannot split tokens.
                    lineno += 1;
                    i += if next == '\r' { 3 } else { 2 };
                } else if !c_like && ch == '#' {
                    state = State::LineComment;
                    i += 1;
                } else if c_like && ch == '/' && next == '/' {
                    state = State::LineComment;
                    i += 2;
                } else if c_like && ch == '/' && next == '*' {
                    state = State::BlockComment;
                    i += 2;
                } else if ch == '"' || ch == '\'' {
                    if c_like && ch == '\'' {
                        let prev = if i > 0 { chars[i - 1] } else { '\0' };
                        if prev.is_ascii_alphanumeric() && next.is_ascii_alphanumeric() {
                            cur.push(ch);
                            i += 1;
                            continue;
                        }
                    }
                    let is_raw = if !c_like {
                        let p1 = if i > 0 { chars[i - 1] } else { '\0' };
                        let p2 = if i > 1 { chars[i - 2] } else { '\0' };
                        let p3 = if i > 2 { chars[i - 3] } else { '\0' };
                        let raw1 =
                            (p1 == 'r' || p1 == 'R') && !p2.is_ascii_alphanumeric() && p2 != '_';
                        let raw2 = ((p1 == 'r' || p1 == 'R')
                            && matches!(p2, 'b' | 'B' | 'f' | 'F')
                            || (p2 == 'r' || p2 == 'R') && matches!(p1, 'b' | 'B' | 'f' | 'F'))
                            && !p3.is_ascii_alphanumeric()
                            && p3 != '_';
                        raw1 || raw2
                    } else {
                        false
                    };
                    let triple = next == ch && next2 == ch;
                    cur.push('"');
                    cur.push('"');
                    state = State::Str {
                        quote: ch,
                        triple,
                        raw: is_raw,
                    };
                    i += if triple { 3 } else { 1 };
                } else {
                    cur.push(ch);
                    i += 1;
                }
            }
            State::LineComment => {
                if ch == '\n' {
                    out.push((lineno, std::mem::take(&mut cur)));
                    lineno += 1;
                    state = State::Code;
                }
                i += 1;
            }
            State::BlockComment => {
                if ch == '\n' {
                    out.push((lineno, std::mem::take(&mut cur)));
                    lineno += 1;
                    i += 1;
                } else if ch == '*' && next == '/' {
                    cur.push(' ');
                    state = State::Code;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            State::Str { quote, triple, raw } => {
                if !raw && ch == '\\' && i + 1 < len {
                    if next == '\n' {
                        out.push((lineno, std::mem::take(&mut cur)));
                        lineno += 1;
                    }
                    i += 2;
                } else if triple && ch == quote && next == quote && next2 == quote {
                    state = State::Code;
                    i += 3;
                } else if !triple && ch == quote {
                    state = State::Code;
                    i += 1;
                } else if ch == '\n' {
                    out.push((lineno, std::mem::take(&mut cur)));
                    lineno += 1;
                    if !triple {
                        state = State::Code;
                    }
                    i += 1;
                } else {
                    i += 1;
                }
            }
        }
    }
    if !cur.is_empty() || source.is_empty() || !source.ends_with('\n') {
        out.push((lineno, cur));
    }
    out
}
