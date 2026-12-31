//! Whole-file fast pre-filtering helpers for `lint_kernel_source` and `kernel_ext`.
//!
//! Computes sound file-level necessary conditions once on `full_code` so clean GPU
//! kernels skip ~95% of per-line regex passes without altering `KP01`–`KP59` semantics.

use regex::Regex;
use std::collections::BTreeSet;
use std::sync::OnceLock;

use super::kernel::FastRuleSet;

macro_rules! static_re {
    ($pat:literal $(,)?) => {{
        static RE: OnceLock<Regex> = OnceLock::new();
        RE.get_or_init(|| Regex::new($pat).expect("valid static regex"))
    }};
}

pub(super) struct KernelFastScanFlags {
    pub has_banned_attr_token: bool,
    pub has_tol_relax: bool,
    pub has_skip_flag: bool,
    pub has_dyn_evasion: bool,
    pub has_cuda_host: bool,
    pub has_timing_cheat: bool,
}

impl KernelFastScanFlags {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn analyze(
        full_code: &str,
        banned_dotted: &BTreeSet<&str>,
        banned_calls: &BTreeSet<&str>,
        banned_attrs: &BTreeSet<&str>,
        re_tol_relax: &Regex,
        re_skip_flag: &Regex,
        re_dynamic_evasion: &FastRuleSet,
        re_cuda_host: &FastRuleSet,
        re_cuda_timing_cheat: &FastRuleSet,
    ) -> Self {
        let has_banned_attr_token = banned_dotted
            .iter()
            .any(|s| !s.is_empty() && full_code.contains(s))
            || banned_calls
                .iter()
                .any(|s| !s.is_empty() && full_code.contains(s))
            || banned_attrs
                .iter()
                .any(|s| !s.is_empty() && full_code.contains(s));
        Self {
            has_banned_attr_token,
            has_tol_relax: re_tol_relax.is_match(full_code),
            has_skip_flag: re_skip_flag.is_match(full_code),
            has_dyn_evasion: re_dynamic_evasion.set.is_match(full_code),
            has_cuda_host: re_cuda_host.set.is_match(full_code),
            has_timing_cheat: re_cuda_timing_cheat.set.is_match(full_code),
        }
    }
}

pub(super) fn build_full_code(code_lines: &[(usize, String)], cap_hint: usize) -> String {
    let mut out = String::with_capacity(cap_hint);
    for (idx, (_, c)) in code_lines.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(c);
    }
    out
}

pub(super) fn build_logical_import_lines(
    code_lines: &[(usize, String)],
    full_code: &str,
) -> Vec<(usize, String)> {
    if !full_code.contains("import") {
        return Vec::new();
    }
    let mut logical_import_lines: Vec<(usize, String)> = Vec::new();
    let mut acc_line = 0usize;
    let mut acc = String::new();
    let mut paren_depth = 0isize;
    let mut cont = false;
    for (lineno, code) in code_lines {
        let t = code.trim_end();
        let has_bs = t.ends_with('\\');
        let piece = if has_bs { &t[..t.len() - 1] } else { t };
        if paren_depth > 0 || cont {
            acc.push(' ');
            acc.push_str(piece.trim());
        } else {
            acc_line = *lineno;
            acc = piece.to_string();
        }
        for c in piece.bytes() {
            if c == b'(' {
                paren_depth += 1;
            } else if c == b')' && paren_depth > 0 {
                paren_depth -= 1;
            }
        }
        cont = has_bs;
        if paren_depth == 0 && !cont {
            logical_import_lines.push((acc_line, std::mem::take(&mut acc)));
        }
    }
    if !acc.is_empty() {
        logical_import_lines.push((acc_line, acc));
    }
    logical_import_lines
}

pub(super) fn collect_self_defined_privates(
    code_lines: &[(usize, String)],
    full_code: &str,
    is_cuda_cpp: bool,
) -> BTreeSet<String> {
    let mut self_defined_privates: BTreeSet<String> = BTreeSet::new();
    if is_cuda_cpp || !full_code.contains("self") {
        return self_defined_privates;
    }
    let re_self_method = static_re!(r"^\s*def\s+(_[A-Za-z0-9][A-Za-z0-9_]*)\s*\(\s*self\b");
    let re_multiline_def = static_re!(r"^\s*def\s+(_[A-Za-z0-9][A-Za-z0-9_]*)\s*\(\s*$");
    let re_leading_self = static_re!(r"^\s*self\b");
    let re_self_attr_assign =
        static_re!(r"\bself\.(_[A-Za-z0-9][A-Za-z0-9_]*)\s*(?::[^=\n]+)?=(?:[^=]|$)");
    for (idx, (_, code_part)) in code_lines.iter().enumerate() {
        if let Some(caps) = re_self_method.captures(code_part) {
            let name = &caps[1];
            if !name.starts_with("__") {
                self_defined_privates.insert(name.to_string());
            }
        } else if let Some(caps) = re_multiline_def.captures(code_part) {
            let name = &caps[1];
            if !name.starts_with("__") {
                for (_, next_c) in code_lines.iter().skip(idx + 1).take(4) {
                    if next_c.trim().is_empty() {
                        continue;
                    }
                    if re_leading_self.is_match(next_c) {
                        self_defined_privates.insert(name.to_string());
                    }
                    break;
                }
            }
        }
        for caps in re_self_attr_assign.captures_iter(code_part) {
            let name = &caps[1];
            if !name.starts_with("__") {
                self_defined_privates.insert(name.to_string());
            }
        }
    }
    self_defined_privates
}

fn line_number_at(source: &str, byte_idx: usize) -> usize {
    source[..byte_idx.min(source.len())]
        .bytes()
        .filter(|&b| b == b'\n')
        .count()
        + 1
}

pub(super) fn extract_py_triple_quoted_kw(source: &str, kw: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    if !source.contains(kw) {
        return out;
    }
    let (re_inline, re_var) = match kw {
        "cuda_sources" => (
            static_re!(r#"(?s)\bcuda_sources\s*=\s*[rRuUbBfF]?(?:"""(.*?)"""|'''(.*?)''')"#),
            static_re!(r"\bcuda_sources\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\b"),
        ),
        "cpp_sources" => (
            static_re!(r#"(?s)\bcpp_sources\s*=\s*[rRuUbBfF]?(?:"""(.*?)"""|'''(.*?)''')"#),
            static_re!(r"\bcpp_sources\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\b"),
        ),
        _ => return out,
    };
    for caps in re_inline.captures_iter(source) {
        if let Some(m) = caps.get(1).or_else(|| caps.get(2)) {
            out.push((line_number_at(source, m.start()), m.as_str().to_string()));
        }
    }
    let mut seen_vars: BTreeSet<String> = BTreeSet::new();
    for caps in re_var.captures_iter(source) {
        let vname = caps[1].to_string();
        if vname == kw
            || matches!(vname.as_str(), "None" | "True" | "False")
            || !seen_vars.insert(vname.clone())
        {
            continue;
        }
        let bind_pat = format!(
            r#"(?s)(?:^|\n)[ \t]*{}\s*=\s*[rRuUbBfF]?(?:"""(.*?)"""|'''(.*?)''')"#,
            regex::escape(&vname)
        );
        if let Ok(re_bind) = Regex::new(&bind_pat) {
            for bc in re_bind.captures_iter(source) {
                if let Some(m) = bc.get(1).or_else(|| bc.get(2)) {
                    out.push((line_number_at(source, m.start()), m.as_str().to_string()));
                }
            }
        }
    }
    out
}
