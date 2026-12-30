//! Recurring single-file GPU kernel defects, one rule id per failure mechanism (`KP53`-`KP59`).
//!
//! - `KP53`: element or byte counts and flattened indices kept in 32 bits.
//! - `KP54`: wave-width assumptions (short shuffle masks, lane-indexed arrays sized for one width).
//! - `KP55`: a launch that ignores the stream its caller passed in.
//! - `KP56`: undefined values (accumulating into `torch.empty`, reducing masked loads without
//!   `other`, non-void functions without `return`).
//! - `KP57`: precision or NaN semantics lost (half accumulators, NaN-unsafe assumptions).
//! - `KP58`: a branch that overwrites the result of the narrower test above it.
//! - `KP59`: buffers pinned to the default device instead of the input's device.
//!
//! Every finding is a `Warning`: these are review prompts, never blocking verdicts. A sub-rule is
//! kept only if, on development pairs, it clears on fixes more often than on the reversed pairs.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use regex::Regex;

use crate::lint::{excerpt_of, LintDiagnostic, Severity};

macro_rules! static_re {
    ($pat:literal $(,)?) => {{
        static RE: OnceLock<Regex> = OnceLock::new();
        RE.get_or_init(|| Regex::new($pat).expect("valid static regex"))
    }};
}

struct Sink<'a> {
    raw: &'a [&'a str],
    seen: BTreeSet<(&'static str, usize)>,
    out: &'a mut Vec<LintDiagnostic>,
}

impl Sink<'_> {
    fn warn(&mut self, rule: &'static str, line: usize, message: String) {
        if !self.seen.insert((rule, line)) {
            return;
        }
        let orig = self.raw.get(line.saturating_sub(1)).copied().unwrap_or("");
        self.out.push(LintDiagnostic {
            rule_id: rule.into(),
            severity: Severity::Warning,
            line,
            message,
            excerpt: excerpt_of(orig),
        });
    }
}

fn has_word(hay: &str, word: &str) -> bool {
    super::cpp_verify::contains_word(hay, word)
}

// ---------------------------------------------------------------------------------------------
// CUDA / HIP / MACA C++
// ---------------------------------------------------------------------------------------------

struct CppFn {
    header: String,
    header_line: usize,
    /// Indices into `code_lines`, from the line with `{` to the line with the matching `}`.
    body: (usize, usize),
}

/// Function definitions found by brace matching; class, namespace and control blocks are skipped.
fn cpp_functions(code: &[(usize, String)]) -> Vec<CppFn> {
    let re_ctl =
        static_re!(r"\b(?:if|for|while|switch|catch|namespace|struct|class|enum|union|do|else)\b");
    let mut out = Vec::new();
    let mut head = String::new();
    let mut head_line = 0usize;
    let mut open: Option<(i32, usize, String, usize)> = None;
    let mut depth = 0i32;
    for (idx, (ln, text)) in code.iter().enumerate() {
        if text.trim_start().starts_with('#') {
            continue;
        }
        for ch in text.chars() {
            match ch {
                '{' => {
                    let h = head.trim();
                    let tail =
                        h.trim_end_matches(|c: char| c.is_alphanumeric() || c == '_' || c == ' ');
                    if open.is_none()
                        && h.contains('(')
                        && tail.ends_with(')')
                        && !re_ctl.is_match(h.split('(').next().unwrap_or(""))
                    {
                        open = Some((depth, idx, h.to_string(), head_line));
                    }
                    depth += 1;
                    head.clear();
                }
                '}' => {
                    depth -= 1;
                    if let Some((d, start, h, hl)) = open.take() {
                        if depth <= d {
                            out.push(CppFn {
                                header: h,
                                header_line: hl,
                                body: (start, idx),
                            });
                        } else {
                            open = Some((d, start, h, hl));
                        }
                    }
                    head.clear();
                }
                ';' => head.clear(),
                _ => {
                    if head.trim().is_empty() && !ch.is_whitespace() {
                        head_line = *ln;
                    }
                    head.push(ch);
                }
            }
        }
        head.push(' ');
    }
    out
}

pub fn check_cpp(code: &[(usize, String)], raw: &[&str], out: &mut Vec<LintDiagnostic>) {
    let mut sink = Sink {
        raw,
        seen: BTreeSet::new(),
        out,
    };
    let fns = cpp_functions(code);
    cpp_narrow_counts(code, &mut sink);
    cpp_wave_width(code, raw, &mut sink);
    cpp_ignored_stream(code, &fns, &mut sink);
    cpp_missing_return(code, &fns, &mut sink);
    cpp_precision(code, &mut sink);
}

fn cpp_narrow_counts(code: &[(usize, String)], sink: &mut Sink) {
    let re_from_count = static_re!(
        r"\b(?:int|int32_t|unsigned|uint32_t)\s+([A-Za-z_]\w*)\s*=\s*[^;]*(?:\bsizes\s*\[|\bnumel\s*\(|\bnelement\s*\(|\bnbytes\s*\()"
    );
    let re_count_decl = static_re!(
        r"\b(?:int|int32_t|unsigned|uint32_t)\s+((?:\w*_)?(?:n?bytes|numel|nelements|num_elements|chunk_size)|sizes)\s*(?:[;,)=]|\[)"
    );
    let re_flat = static_re!(
        r"\b(?:int|int32_t|unsigned|uint32_t)\s+(\w*(?:idx|index|offset|pos)\w*)\s*=\s*([A-Za-z_]\w*)\s*\*\s*([A-Za-z_]\w*)\s*\+\s*[A-Za-z_]\w*\s*;"
    );
    let re_tile = static_re!(r"(?i:thread|lane|warp|group|tile)|^k[A-Z]|^[A-Z0-9_]+$");
    for (ln, c) in code {
        if !["int", "unsigned"].iter().any(|t| c.contains(t))
            || !c.contains(['=', ';', ',', ')', '['])
        {
            continue;
        }
        if let Some(m) = re_from_count
            .captures(c)
            .or_else(|| re_count_decl.captures(c))
        {
            sink.warn("KP53", *ln, format!(
                "narrow-element-count: `{}` holds an element or byte count in 32 bits and wraps past 2^31; use `int64_t` / `size_t`", &m[1]));
        } else if let Some(m) = re_flat.captures(c) {
            // `lane * TILE + i` style products are bounded by the tile, not by the tensor.
            if !re_tile.is_match(&m[2]) && !re_tile.is_match(&m[3]) {
                sink.warn("KP53", *ln, format!(
                    "narrow-flat-index: `{} = {} * {} + ...` flattens a 2-D position in 32 bits and wraps past 2^31 elements", &m[1], &m[2], &m[3]));
            }
        }
    }
}

fn parse_int(tok: &str) -> Option<u64> {
    let t = tok.trim().trim_end_matches(['u', 'U', 'l', 'L']);
    match t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => t.parse().ok(),
    }
}

fn cpp_wave_width(code: &[(usize, String)], raw: &[&str], sink: &mut Sink) {
    let re_shfl = static_re!(
        r"__shfl_(?:down|up|xor)_sync\s*\(\s*(0[xX][0-9a-fA-F]+[uUlL]*)\s*,\s*[^,;]+,\s*(\d+)\s*\)"
    );
    let re_shared = static_re!(r"__shared__\s+[\w:<>]+\s+(\w+)\s*\[\s*(\w+)\s*\]");
    let re_const = static_re!(
        r"(?:#\s*define\s+|\bconst(?:expr)?\s+(?:static\s+)?\w+\s+)(\w+)\s*=?\s*\(?\s*(\d+)\s*\)?\s*(?:;|$)"
    );
    let re_fixed = static_re!(
        r"(?i)(?:\bconstexpr\s+\w+\s+|#\s*define\s+)(\w*warp_?(?:size|threads)\w*)\s*=?\s*(?:32|64)\b"
    );
    let multi_vendor = raw.iter().any(|l| {
        [
            "HIP_PLATFORM",
            "USE_ROCM",
            "__HIP",
            "ROCM_",
            "AMDGCN",
            "hip/",
        ]
        .iter()
        .any(|t| l.contains(t))
    });
    let consts: BTreeMap<&str, u64> = code
        .iter()
        .filter(|(_, c)| c.contains("const") || c.contains("define"))
        .filter_map(|(_, c)| re_const.captures(c))
        .filter_map(|m| Some((m.get(1)?.as_str(), m[2].parse().ok()?)))
        .collect();
    let mut arrays: BTreeMap<String, u64> = BTreeMap::new();
    for (ln, c) in code {
        let shuffles = if c.contains("__shfl_") {
            c.as_str()
        } else {
            ""
        };
        for m in re_shfl.captures_iter(shuffles) {
            if let (Some(mask), Some(off)) = (parse_int(&m[1]), parse_int(&m[2])) {
                if off > 0 && off < 64 && mask >> off == 0 {
                    sink.warn("KP54", *ln, format!(
                        "shuffle-mask-excludes-source: mask `{}` leaves out every lane reached by offset {off}; those lanes return undefined values", &m[1]));
                }
            }
        }
        if let Some(m) = c
            .contains("__shared__")
            .then(|| re_shared.captures(c))
            .flatten()
        {
            let n = parse_int(&m[2]).or_else(|| consts.get(&m[2]).copied());
            if let Some(n) = n.filter(|n| *n < 64) {
                arrays.insert(m[1].to_string(), n);
            }
        }
        for (a, n) in &arrays {
            for idx in ["lane_id", "lane", "laneId"] {
                if c.contains(&format!("{a}[{idx}]")) && !c.contains(&format!("{idx} <")) {
                    sink.warn("KP54", *ln, format!(
                        "lane-index-exceeds-array: `{a}` has {n} entries but `{idx}` reaches 63 on 64-lane waves"));
                }
            }
        }
        if multi_vendor && (c.contains("const") || c.contains("define")) {
            if let Some(m) = re_fixed.captures(c) {
                sink.warn("KP54", *ln, format!(
                    "fixed-wave-width: `{}` is a literal in a file built for several vendors; AMD parts use 32 or 64 lanes, derive it from the target", &m[1]));
            }
        }
    }
}

fn cpp_ignored_stream(code: &[(usize, String)], fns: &[CppFn], sink: &mut Sink) {
    let re_param = static_re!(r"\b(?:cuda|hip|mc)Stream_t\s+(\w+)");
    for f in fns {
        let Some(stream) = re_param.captures(&f.header).map(|m| m[1].to_string()) else {
            continue;
        };
        for i in f.body.0..=f.body.1 {
            let (ln, c) = &code[i];
            let Some(p) = c.find("<<<") else { continue };
            let mut cfg = c[p + 3..].to_string();
            let mut j = i;
            while !cfg.contains(">>>") && j < f.body.1 && j < i + 6 {
                j += 1;
                cfg.push_str(&code[j].1);
            }
            let Some(e) = cfg.find(">>>") else { continue };
            if !has_word(&cfg[..e], &stream) {
                sink.warn("KP55", *ln, format!(
                    "launch-ignores-stream: the caller passes `{stream}` but this launch runs on the default stream and races with earlier work"));
            }
        }
    }
}

fn cpp_missing_return(code: &[(usize, String)], fns: &[CppFn], sink: &mut Sink) {
    let re_typed = static_re!(
        r"(?:^|\s)(?:bool|int|int32_t|int64_t|size_t|float|double|half|__half)\s+\w+\s*\("
    );
    let re_exit =
        static_re!(r"\b(?:return|throw|abort|exit|asm|__asm__|goto)\b|unreachable|[A-Z_]{4,}\s*\(");
    for f in fns {
        let before = f.header.rsplit([':', '}']).next().unwrap_or(&f.header);
        if f.header.contains('=') || !re_typed.is_match(before) || has_word(&f.header, "main") {
            continue;
        }
        if !code[f.body.0..=f.body.1]
            .iter()
            .any(|(_, c)| re_exit.is_match(c))
        {
            sink.warn("KP56", f.header_line, "missing-return: non-void function never returns a value, which is undefined behaviour".into());
        }
    }
}

fn cpp_precision(code: &[(usize, String)], sink: &mut Sink) {
    let re_half = static_re!(r"\b(?:half|__half|__nv_bfloat16)\s+(\w+)\s*(?:=|\{)");
    let re_mac = static_re!(r"^\s*\w+\s*\+=\s*\w+\s*\[[^\]]+\]\s*\*\s*\w+\s*\[[^\]]+\]\s*;");
    let re_assume = static_re!(r"__builtin_assume\s*\(\s*(\w+)\s*(?:>=|<=|>|<)\s*0");
    let templated = code.iter().any(|(_, c)| c.contains("template"));
    for (i, (ln, c)) in code.iter().enumerate() {
        if let Some(m) = (c.contains("half") || c.contains("bfloat16"))
            .then(|| re_half.captures(c))
            .flatten()
        {
            let v = &m[1];
            let accumulates = code[i + 1..code.len().min(i + 40)].iter().any(|(_, t)| {
                t.contains(&format!("{v} +=")) || t.contains(&format!("{v} = __hadd({v}"))
            });
            if accumulates {
                sink.warn("KP57", *ln, format!(
                    "half-accumulator: `{v}` sums in 16 bits, dropping small addends and overflowing at 65504; accumulate in float"));
            }
        }
        if templated && c.contains("+=") && re_mac.is_match(c) {
            sink.warn("KP57", *ln, "product-in-element-type: the product is rounded in the element type before it is accumulated; cast the factors to the accumulator type".into());
        }
        if let Some(m) = c
            .contains("__builtin_assume")
            .then(|| re_assume.captures(c))
            .flatten()
        {
            let int_typed = code.iter().any(|(_, t)| {
                ["int ", "int32_t ", "int64_t ", "size_t ", "unsigned "]
                    .iter()
                    .any(|ty| t.contains(&format!("{ty}{}", &m[1])))
            });
            if !int_typed {
                sink.warn("KP57", *ln, format!(
                    "nan-unsafe-assume: `{}` may be NaN, which makes this comparison false and the assumption undefined behaviour", &m[1]));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Triton / Python hosts
// ---------------------------------------------------------------------------------------------

struct PyDef {
    name: String,
    params: Vec<String>,
    jit: bool,
    /// Logical lines `(line, indent, text)` with brackets joined.
    body: Vec<(usize, usize, String)>,
}

fn py_logical(code: &[(usize, String)]) -> Vec<(usize, usize, String)> {
    let mut out: Vec<(usize, usize, String)> = Vec::new();
    let mut depth = 0i32;
    for (ln, c) in code {
        if depth <= 0 {
            if c.trim().is_empty() {
                continue;
            }
            out.push((*ln, c.len() - c.trim_start().len(), c.trim().to_string()));
            depth = 0;
        } else if let Some(last) = out.last_mut() {
            last.2.push(' ');
            last.2.push_str(c.trim());
        }
        for b in c.bytes() {
            depth += i32::from(matches!(b, b'(' | b'[' | b'{'));
            depth -= i32::from(matches!(b, b')' | b']' | b'}'));
        }
    }
    out
}

fn py_defs(lines: &[(usize, usize, String)]) -> Vec<PyDef> {
    let re_def = static_re!(r"^def\s+(\w+)\s*\((.*)\)\s*(?:->.*)?:");
    let mut out = Vec::new();
    for (i, (_, ind, t)) in lines.iter().enumerate() {
        let Some(m) = re_def.captures(t) else {
            continue;
        };
        let params = super::py_ast::split_top_level(&m[2], ',')
            .iter()
            .map(|p| p.split([':', '=']).next().unwrap_or("").trim().to_string())
            .filter(|p| !p.is_empty())
            .collect();
        let jit = lines[..i]
            .iter()
            .rev()
            .take_while(|(_, pi, pt)| pi == ind && pt.starts_with('@'))
            .any(|(_, _, pt)| pt.contains(".jit"));
        let body = lines[i + 1..]
            .iter()
            .take_while(|(_, bi, _)| bi > ind)
            .cloned()
            .collect();
        out.push(PyDef {
            name: m[1].to_string(),
            params,
            jit,
            body,
        });
    }
    out
}

/// Text of the bracket group that starts at `open` (which must index an opening bracket).
fn group_at(s: &str, open: usize) -> Option<&str> {
    let mut d = 0i32;
    for (i, b) in s.bytes().enumerate().skip(open) {
        d += i32::from(matches!(b, b'(' | b'[' | b'{'));
        d -= i32::from(matches!(b, b')' | b']' | b'}'));
        if d == 0 {
            return Some(&s[open + 1..i]);
        }
    }
    None
}

fn call_args<'a>(s: &'a str, callee: &str) -> Vec<&'a str> {
    let pat = format!("{callee}(");
    s.match_indices(&pat)
        .filter_map(|(p, _)| group_at(s, p + pat.len() - 1))
        .collect()
}

pub fn check_python(code: &[(usize, String)], raw: &[&str], out: &mut Vec<LintDiagnostic>) {
    let lines = py_logical(code);
    let defs = py_defs(&lines);
    let mut sink = Sink {
        raw,
        seen: BTreeSet::new(),
        out,
    };
    for d in &defs {
        if d.jit || d.body.iter().any(|(_, _, t)| t.contains("tl.load(")) {
            py_kernel_loads(d, &mut sink);
        } else {
            py_empty_accumulators(d, &defs, &mut sink);
            py_default_device(d, raw, &mut sink);
            py_overwritten_branch(d, &mut sink);
        }
    }
}

fn py_kernel_loads(d: &PyDef, sink: &mut Sink) {
    let re_assign = static_re!(r"^(\w+)\s*=\s*([^=].*)$");
    let mut undefined: BTreeSet<String> = BTreeSet::new();
    for (ln, _, t) in &d.body {
        for red in ["tl.sum", "tl.max", "tl.min"] {
            for a in call_args(t, red) {
                if a.contains("where(") || a.contains("mask") {
                    continue;
                }
                if let Some(v) = undefined.iter().find(|v| has_word(a, v)) {
                    sink.warn("KP56", *ln, format!(
                        "reduces-undefined-lanes: `{v}` was loaded with a mask but no `other`, so masked lanes are undefined when `{red}` reads them"));
                }
            }
        }
        if let Some(m) = re_assign.captures(t) {
            let masked_load = m[2].starts_with("tl.load(")
                && call_args(&m[2], "tl.load").first().is_some_and(|a| {
                    let parts = super::py_ast::split_top_level(a, ',');
                    parts.len() == 2 && parts[1].trim_start().starts_with("mask")
                });
            if masked_load {
                undefined.insert(m[1].to_string());
            } else {
                undefined.remove(&m[1]);
            }
        }
    }
}

fn py_empty_accumulators(d: &PyDef, defs: &[PyDef], sink: &mut Sink) {
    let re_empty = static_re!(r"^(\w+)\s*=\s*torch\.empty(?:_like)?\(");
    let re_launch = static_re!(r"\b(\w+)\s*\[");
    let mut empties: BTreeMap<String, usize> = BTreeMap::new();
    for (ln, _, t) in &d.body {
        if let Some(m) = re_empty.captures(t) {
            empties.insert(m[1].to_string(), *ln);
        }
        for m in re_launch.captures_iter(t) {
            let Some(k) = defs.iter().find(|k| k.jit && k.name == m[1]) else {
                continue;
            };
            let open = m.get(0).map_or(0, |x| x.end() - 1);
            let Some(grid) = group_at(t, open) else {
                continue;
            };
            let call = open + grid.len() + 2;
            if t.as_bytes().get(call) != Some(&b'(') {
                continue;
            }
            let Some(args) = group_at(t, call) else {
                continue;
            };
            for (i, a) in super::py_ast::split_top_level(args, ',').iter().enumerate() {
                let (Some(p), Some(ln0)) = (k.params.get(i), empties.get(a.trim())) else {
                    continue;
                };
                let adds = k.body.iter().any(|(_, _, b)| {
                    call_args(b, "tl.atomic_add")
                        .iter()
                        .any(|x| has_word(super::py_ast::split_top_level(x, ',')[0], p))
                });
                if adds {
                    sink.warn("KP56", *ln0, format!(
                        "accumulates-into-uninitialized: `{}` comes from `torch.empty` but `{}` adds into it atomically; allocate it with `torch.zeros`", a.trim(), k.name));
                }
            }
        }
    }
}

fn py_default_device(d: &PyDef, raw: &[&str], sink: &mut Sink) {
    let re_dev = static_re!(
        r#"torch\.(?:empty|zeros|ones|full|arange|tensor)\(.*device\s*=\s*(?:["']cuda["']|torch\.cuda\.current_device\(\))"#
    );
    let Some(p) = d.params.iter().find(|p| {
        d.body.iter().any(|(_, _, t)| {
            [".shape", ".dtype", ".device", ".stride("]
                .iter()
                .any(|a| t.contains(&format!("{p}{a}")))
        })
    }) else {
        return;
    };
    for (ln, _, _) in &d.body {
        if raw
            .get(ln.saturating_sub(1))
            .is_some_and(|r| re_dev.is_match(r))
        {
            sink.warn("KP59", *ln, format!(
                "buffer-on-default-device: allocated on the current CUDA device although `{p}` may live on another GPU; use `device={p}.device`"));
        }
    }
}

/// `if v < 8: x = a` followed by `if v < 9: x = b`: the second test also matches the first case.
fn py_overwritten_branch(d: &PyDef, sink: &mut Sink) {
    let re_if = static_re!(r"^if\s+(.+?)\s*(<=?|>=?)\s*(\d+)\s*:");
    let heads: Vec<usize> = (0..d.body.len())
        .filter(|i| re_if.is_match(&d.body[*i].2))
        .collect();
    for w in heads.windows(2) {
        let (a, b) = (&d.body[w[0]], &d.body[w[1]]);
        let (Some(ma), Some(mb)) = (re_if.captures(&a.2), re_if.captures(&b.2)) else {
            continue;
        };
        let block = &d.body[w[0] + 1..w[1]];
        if a.1 != b.1 || block.iter().any(|x| x.1 <= a.1) || ma[1] != mb[1] || ma[2] != mb[2] {
            continue;
        }
        let (x, y): (i64, i64) = (ma[3].parse().unwrap_or(0), mb[3].parse().unwrap_or(0));
        let subsumed = if ma[2].starts_with('<') {
            y >= x
        } else {
            y <= x
        };
        let sets = |ls: &[(usize, usize, String)]| -> BTreeSet<String> {
            ls.iter()
                .filter_map(|l| l.2.split_once(" = ").map(|p| p.0.to_string()))
                .collect()
        };
        let after: Vec<_> = d.body[w[1] + 1..]
            .iter()
            .take_while(|l| l.1 > b.1)
            .cloned()
            .collect();
        let leaves = block
            .iter()
            .any(|l| l.2.starts_with("return") || l.2.starts_with("raise"));
        if subsumed && !leaves && !sets(block).is_disjoint(&sets(&after)) {
            sink.warn("KP58", b.0, "branch-overwrites-previous: this test also matches the case handled just above and overwrites its result; use `elif`".into());
        }
    }
}
