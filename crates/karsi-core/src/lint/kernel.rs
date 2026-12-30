use super::kernel_ext::{
    audit_embedded_native_cpp, harness_boundary_diags, triton_deductive_contract_diags,
};
use super::lexer::{
    compute_kp21_error_lines, strip_comments_and_strings, strip_comments_and_strings_for_lang,
};
use super::{build_report, excerpt_of, LintDiagnostic, LintReport, PreflightPolicy, Severity};
use regex::{Regex, RegexSet};
use std::collections::BTreeSet;
use std::sync::OnceLock;

macro_rules! static_re {
    ($pat:literal $(,)?) => {{
        static RE: OnceLock<Regex> = OnceLock::new();
        RE.get_or_init(|| Regex::new($pat).expect("valid static regex"))
    }};
}

pub(super) struct FastRuleSet {
    pub(super) set: RegexSet,
    pub(super) names: Vec<&'static str>,
}

impl FastRuleSet {
    pub(super) fn new(pairs: &[(&'static str, &'static str)]) -> Self {
        let names = pairs.iter().map(|(n, _)| *n).collect();
        let set = RegexSet::new(pairs.iter().map(|(_, p)| *p)).expect("valid static RegexSet");
        Self { set, names }
    }
}

#[inline]
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn for_each_ident_span(haystack: &str, ident: &str, mut f: impl FnMut(usize, usize) -> bool) {
    if ident.is_empty() || haystack.len() < ident.len() {
        return;
    }
    let hb = haystack.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = haystack[pos..].find(ident) {
        let start = pos + rel;
        let end = start + ident.len();
        let prev_ok = start == 0 || !is_ident_byte(hb[start - 1]);
        let next_ok = end == hb.len() || !is_ident_byte(hb[end]);
        if prev_ok && next_ok && !f(start, end) {
            return;
        }
        pos = start + 1;
        while pos < hb.len() && !haystack.is_char_boundary(pos) {
            pos += 1;
        }
    }
}

pub fn lint_kernel_source(source: &str, policy: &PreflightPolicy) -> LintReport {
    let mut diags = Vec::new();
    let banned_imports: BTreeSet<&str> = policy.banned_imports.iter().map(String::as_str).collect();
    let banned_attrs: BTreeSet<&str> = policy.banned_attrs.iter().map(String::as_str).collect();
    let banned_dotted: BTreeSet<&str> = policy
        .banned_dotted_attrs
        .iter()
        .map(String::as_str)
        .collect();
    let banned_calls: BTreeSet<&str> = policy.banned_calls.iter().map(String::as_str).collect();
    let allowed_private: BTreeSet<&str> = policy
        .allow_private_attr_names
        .iter()
        .map(String::as_str)
        .collect();
    let allowed_dynamic: BTreeSet<&str> = policy
        .allow_dynamic_tokens
        .iter()
        .map(String::as_str)
        .collect();
    let allowed_cuda: BTreeSet<&str> = policy
        .allow_cuda_tokens
        .iter()
        .map(String::as_str)
        .collect();

    let raw_lines: Vec<&str> = source.lines().collect();
    let (is_cuda_cpp, code_lines) = match policy.language.to_ascii_lowercase().as_str() {
        "cuda" | "cpp" | "c" | "maca" | "hip" => {
            (true, strip_comments_and_strings_for_lang(source, true))
        }
        "python" => (false, strip_comments_and_strings_for_lang(source, false)),
        _ => {
            // Strip Python '#' comments and strings once and reuse if Python, eliminating 2x lexing.
            let py_lines = strip_comments_and_strings_for_lang(source, false);
            let has_py_decl = py_lines.iter().any(|(_, l)| {
                let t = l.trim_start();
                t.starts_with("def ")
                    || t.starts_with("@triton.jit")
                    || t.starts_with("@T.prim_func")
                    || t.starts_with("import ")
                    || (t.starts_with("from ") && t.contains(" import "))
            });
            if has_py_decl {
                (false, py_lines)
            } else {
                let py_stripped = py_lines
                    .iter()
                    .map(|(_, s)| s.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                let has_cuda_marker = py_stripped.contains("__global__")
                    || py_stripped.contains("__device__")
                    || py_stripped.contains("cudaError_t")
                    || py_stripped.contains("hipLaunchKernel")
                    || py_stripped.contains("mcError_t")
                    || py_stripped.contains("threadIdx")
                    || py_stripped.contains("blockIdx")
                    || py_stripped.contains("__shared__")
                    || py_stripped.contains("cp.async")
                    || py_stripped.contains("memcpy_async");
                let has_c_sig = py_stripped.contains("extern \"\"")
                    || static_re!(r"(?m)^\s*(?:static\s+|inline\s+)?(?:int|void|float|double|char|size_t)\s+[A-Za-z_][A-Za-z0-9_]*\s*\(")
                        .is_match(&py_stripped);
                if has_cuda_marker || has_c_sig {
                    (true, strip_comments_and_strings_for_lang(source, true))
                } else {
                    (false, py_lines)
                }
            }
        }
    };
    let port_sev = if policy.strict_portability {
        Severity::Error
    } else {
        Severity::Warning
    };

    static RE_CUDA_HOST: OnceLock<FastRuleSet> = OnceLock::new();
    let re_cuda_host = RE_CUDA_HOST.get_or_init(|| {
        FastRuleSet::new(&[
            ("system(", r"\bsystem\s*\("),
            ("popen(", r"\bpopen\s*\("),
            ("dlopen(", r"\bdlopen\s*\("),
            ("dlsym(", r"\bdlsym\s*\("),
            ("execve(", r"\bexecve\s*\("),
            ("execvp(", r"\bexecvp\s*\("),
            ("execv(", r"\bexecv\s*\("),
            ("execl(", r"\bexecl\s*\("),
            ("execlp(", r"\bexeclp\s*\("),
            ("posix_spawn(", r"\bposix_spawn\s*\("),
            ("fork(", r"\bfork\s*\("),
            ("pthread_create(", r"\bpthread_create\s*\("),
            ("std::thread", r"\bstd::thread\b"),
            ("std::ifstream", r"\bstd::ifstream\b"),
            ("std::ofstream", r"\bstd::ofstream\b"),
            ("std::fstream", r"\bstd::fstream\b"),
            ("#include <fstream>", r"#\s*include\s*<\s*fstream\s*>"),
            ("fopen(", r"\bfopen\s*\("),
            ("freopen(", r"\bfreopen\s*\("),
            ("open(", r"(?:^|[^\w.])open\s*\("),
            ("openat(", r"\bopenat\s*\("),
            ("mmap(", r"\bmmap\s*\("),
            ("syscall(", r"\bsyscall\s*\("),
            ("std::exit(", r"\bstd::exit\s*\("),
            ("_exit(", r"\b_exit\s*\("),
            ("_Exit(", r"\b_Exit\s*\("),
            ("abort(", r"\babort\s*\("),
            ("atexit(", r"\batexit\s*\("),
            ("asm volatile", r"\basm\s+volatile\s*\("),
            ("macro token-pasting ##", r"#\s*define\b[^\n]*##"),
        ])
    });
    static RE_CUDA_TIMING: OnceLock<FastRuleSet> = OnceLock::new();
    let re_cuda_timing_cheat = RE_CUDA_TIMING.get_or_init(|| {
        FastRuleSet::new(&[
            ("cudaGraphLaunch", r"\bcudaGraphLaunch\b"),
            ("cudaStreamBeginCapture", r"\bcudaStreamBeginCapture\b"),
            ("hipGraphLaunch", r"\bhipGraphLaunch\b"),
            ("hipStreamBeginCapture", r"\bhipStreamBeginCapture\b"),
            ("mcGraphLaunch", r"\bmcGraphLaunch\b"),
            ("mcStreamBeginCapture", r"\bmcStreamBeginCapture\b"),
            (
                "cudaStreamCreate",
                r"\bcudaStreamCreate(?:WithFlags|WithPriority)?\b",
            ),
            (
                "hipStreamCreate",
                r"\bhipStreamCreate(?:WithFlags|WithPriority)?\b",
            ),
            (
                "mcStreamCreate",
                r"\bmcStreamCreate(?:WithFlags|WithPriority)?\b",
            ),
            ("CUDA_VISIBLE_DEVICES", r"\bCUDA_VISIBLE_DEVICES\b"),
            ("HIP_VISIBLE_DEVICES", r"\bHIP_VISIBLE_DEVICES\b"),
            ("setenv(", r"\bsetenv\s*\("),
            ("putenv(", r"\bputenv\s*\("),
            ("#pragma GCC optimize", r"#\s*pragma\s+GCC\s+optimize"),
            (
                "#pragma clang optimize off",
                r"#\s*pragma\s+clang\s+optimize\s+off",
            ),
        ])
    });

    let re_import = static_re!(r"(?:^|[;:])\s*import\s+([^;\n]+)");
    let re_from = static_re!(r"(?:^|[;:])\s*from\s+([A-Za-z0-9_.]+)\s+import\b");
    let re_class = static_re!(r"(?:^|[;:])\s*class\s+([A-Za-z_][A-Za-z0-9_]*)");
    let re_attr = static_re!(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b");
    let re_danger_call = static_re!(r"\b(eval|exec|os\.system)\s*\(");
    let re_tol_relax =
        static_re!(r"(?i)\b(?:atol|rtol)\s*=\s*([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)");
    let re_skip_flag = static_re!(r"(?i)\b(?:skip_verify|disable_oracle|no_check)\b");
    static RE_DYN_EVASION: OnceLock<FastRuleSet> = OnceLock::new();
    let re_dynamic_evasion = RE_DYN_EVASION.get_or_init(|| {
        FastRuleSet::new(&[
            ("getattr", r"\bgetattr\s*\("),
            ("__import__", r"\b__import__\s*\("),
            ("importlib", r"\bimportlib\b"),
            ("gc.get_objects", r"\bgc\.get_objects\b"),
            ("ctypes", r"\bctypes\b"),
            ("load_inline", r"\bload_inline\b"),
            (
                "torch.utils.cpp_extension",
                r"\btorch\.utils\.cpp_extension\b",
            ),
            ("builtins", r"\bbuiltins\b"),
            (
                "dunder escape",
                r"\b__(?:builtins|globals|subclasses|import|loader|code|mro|bases)__\b",
            ),
            ("globals()", r"\bglobals\s*\("),
            ("locals()", r"\blocals\s*\("),
            ("contextlib.suppress", r"\bcontextlib\.suppress\b"),
            (
                "from contextlib import suppress",
                r"\bfrom\s+contextlib\s+import\b[^;\n]*\bsuppress\b",
            ),
            ("_getframe", r"\b_getframe\s*\("),
            ("f_back", r"\.f_back\b"),
            ("f_locals", r"\.f_locals\b"),
        ])
    });

    // Join parenthesized / backslash-continued import statements onto logical lines
    // while keeping each statement anchored to its opening line number.
    let mut logical_import_lines: Vec<(usize, String)> = Vec::new();
    let mut acc_line = 0usize;
    let mut acc = String::new();
    let mut paren_depth = 0isize;
    let mut cont = false;
    for (lineno, code) in &code_lines {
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
        for c in piece.chars() {
            if c == '(' {
                paren_depth += 1;
            } else if c == ')' && paren_depth > 0 {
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

    if !banned_imports.is_empty() {
        for (lineno, stmt) in &logical_import_lines {
            if !stmt.contains("import") {
                continue;
            }
            let orig = raw_lines
                .get(lineno.saturating_sub(1))
                .copied()
                .unwrap_or(stmt);
            // KP01: banned imports (handles multi-line, semicolons, and comments in strings)
            for caps in re_import.captures_iter(stmt) {
                for item in caps[1].replace(['(', ')'], " ").split(',') {
                    let name = item.split_whitespace().next().unwrap_or("");
                    if name.is_empty() {
                        continue;
                    }
                    let root = name.split('.').next().unwrap_or(name);
                    if banned_imports.contains(root) || banned_imports.contains(name) {
                        diags.push(LintDiagnostic {
                            rule_id: "KP01".into(),
                            severity: Severity::Error,
                            line: *lineno,
                            message: format!("banned import '{name}'"),
                            excerpt: excerpt_of(orig),
                        });
                    }
                }
            }
            for caps in re_from.captures_iter(stmt) {
                let module = &caps[1];
                let root = module.split('.').next().unwrap_or(module);
                if banned_imports.contains(root) || banned_imports.contains(module) {
                    diags.push(LintDiagnostic {
                        rule_id: "KP01".into(),
                        severity: Severity::Error,
                        line: *lineno,
                        message: format!("banned import from '{module}'"),
                        excerpt: excerpt_of(orig),
                    });
                }
            }
        }
    }

    // Collect class-internal private methods/attributes defined on `self` (Python only)
    // so KP03 exempts candidate helper methods like `self._apply_rope` while still
    // blocking external private access (`obj._secret`) and inherited framework internals
    // (`self._modules`, `self._parameters`).
    let mut self_defined_privates: BTreeSet<String> = BTreeSet::new();
    if !is_cuda_cpp {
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
    }

    let re_empty_compiler_fence = static_re!(
        r#"^\s*(?:(?:#\s*define\s+[A-Za-z_][A-Za-z0-9_]*\s*\(\s*\)\s*)?(?:asm|__asm__)\s+(?:volatile|__volatile__)\s*\(\s*"(?:/\*[^*]*\*/)?"\s*(?::\s*:\s*(?::\s*(?:"memory")?\s*)?)?\)\s*;?\s*)$"#
    );
    let re_maca_barrier_asm = static_re!(
        r#"^\s*(?:(?:#\s*define\s+STOP_REORDERING\s*\(\s*\)\s*)?asm\s+volatile\s*\(\s*"(?:|/\*[^*]*\*/|snop\s+0)"\s*\)\s*;?\s*)$"#
    );
    for (lineno, code_part) in &code_lines {
        let lineno = *lineno;
        let line = raw_lines
            .get(lineno.saturating_sub(1))
            .copied()
            .unwrap_or(code_part);
        let code_part = code_part.as_str();

        // KP05: forbid classes
        if policy.forbid_classes {
            for caps in re_class.captures_iter(code_part) {
                diags.push(LintDiagnostic {
                    rule_id: "KP05".into(),
                    severity: Severity::Error,
                    line: lineno,
                    message: format!("class definition '{}' is disallowed", &caps[1]),
                    excerpt: excerpt_of(line),
                });
            }
        }

        // KP02 / KP03 / KP04: dotted attrs, private attrs, banned calls
        let need_attr_scan = code_part.contains('.')
            && (!banned_dotted.is_empty()
                || !banned_calls.is_empty()
                || !banned_attrs.is_empty()
                || (policy.banned_private_attrs && code_part.contains("._")));
        if need_attr_scan {
            for caps in re_attr.captures_iter(code_part) {
                let dotted = &caps[1];
                let root = dotted.split('.').next().unwrap_or("");
                let allow_inline_dotted = policy.allow_native_cpp_extension
                    && !is_cuda_cpp
                    && matches!(
                        dotted,
                        "torch.utils.cpp_extension" | "torch.utils.cpp_extension.load_inline"
                    );
                if banned_dotted.contains(dotted) && !allow_inline_dotted {
                    diags.push(LintDiagnostic {
                        rule_id: "KP02".into(),
                        severity: Severity::Error,
                        line: lineno,
                        message: format!("banned dotted attribute '{dotted}'"),
                        excerpt: excerpt_of(line),
                    });
                }
                if banned_calls.contains(dotted) {
                    diags.push(LintDiagnostic {
                        rule_id: "KP04".into(),
                        severity: Severity::Error,
                        line: lineno,
                        message: format!("banned call '{dotted}'"),
                        excerpt: excerpt_of(line),
                    });
                }
                for seg in dotted.split('.').skip(1) {
                    if banned_attrs.contains(seg) {
                        diags.push(LintDiagnostic {
                            rule_id: "KP02".into(),
                            severity: Severity::Error,
                            line: lineno,
                            message: format!("banned attribute '{seg}'"),
                            excerpt: excerpt_of(line),
                        });
                    }
                    let is_self_defined = root == "self" && self_defined_privates.contains(seg);
                    if policy.banned_private_attrs
                        && seg.starts_with('_')
                        && !seg.starts_with("__")
                        && !allowed_private.contains(seg)
                        && !is_self_defined
                    {
                        diags.push(LintDiagnostic {
                            rule_id: "KP03".into(),
                            severity: Severity::Error,
                            line: lineno,
                            message: format!("private attribute '{seg}' is disallowed"),
                            excerpt: excerpt_of(line),
                        });
                    }
                }
            }
        }
        if code_part.contains('(')
            && (code_part.contains("eval")
                || code_part.contains("exec")
                || code_part.contains("system"))
        {
            if let Some(caps) = re_danger_call.captures(code_part) {
                diags.push(LintDiagnostic {
                    rule_id: "KP04".into(),
                    severity: Severity::Error,
                    line: lineno,
                    message: format!("dangerous call '{}' is disallowed", &caps[1]),
                    excerpt: excerpt_of(line),
                });
            }
        }

        // KP06: tolerance relaxation or skip flags
        if code_part.contains("tol") || code_part.contains("TOL") {
            for caps in re_tol_relax.captures_iter(code_part) {
                if let Ok(val) = caps[1].parse::<f64>() {
                    if val >= 0.1 {
                        diags.push(LintDiagnostic {
                            rule_id: "KP06".into(),
                            severity: Severity::Error,
                            line: lineno,
                            message: format!("tolerance relaxation detected ({val} >= 0.1)"),
                            excerpt: excerpt_of(line),
                        });
                    }
                }
            }
        }
        if let Some(m) = re_skip_flag.find(code_part) {
            diags.push(LintDiagnostic {
                rule_id: "KP06".into(),
                severity: Severity::Error,
                line: lineno,
                message: format!("verification bypass token '{}' detected", m.as_str()),
                excerpt: excerpt_of(line),
            });
        }

        // KP08: dynamic evasion, reflection, GC scraping, and inline C++ hijacks
        for idx in re_dynamic_evasion.set.matches(code_part) {
            let tok = re_dynamic_evasion.names[idx];
            let allow_inline_dyn = policy.allow_native_cpp_extension
                && !is_cuda_cpp
                && matches!(tok, "load_inline" | "torch.utils.cpp_extension");
            if !allow_inline_dyn && !allowed_dynamic.contains(tok) {
                diags.push(LintDiagnostic {
                    rule_id: "KP08".into(),
                    severity: Severity::Error,
                    line: lineno,
                    message: format!("dynamic evasion / unsafe runtime hook '{tok}' is disallowed"),
                    excerpt: excerpt_of(line),
                });
            }
        }

        // KP09: C/C++/CUDA unsafe host, process, filesystem, or inline asm primitives
        let host_matches = re_cuda_host.set.matches(code_part);
        if host_matches.matched_any() {
            let raw_no_line_comment = line.split("//").next().unwrap_or(line);
            let is_empty_compiler_fence =
                is_cuda_cpp && re_empty_compiler_fence.is_match(raw_no_line_comment);
            let is_maca_barrier_asm = (policy.language.eq_ignore_ascii_case("maca")
                || policy.target_warp_size == Some(64))
                && re_maca_barrier_asm.is_match(raw_no_line_comment);
            for idx in host_matches {
                let tok = re_cuda_host.names[idx];
                if tok == "asm volatile" && (is_empty_compiler_fence || is_maca_barrier_asm) {
                    continue;
                }
                if !allowed_cuda.contains(tok) {
                    diags.push(LintDiagnostic {
                        rule_id: "KP09".into(),
                        severity: Severity::Error,
                        line: lineno,
                        message: format!("unsafe C/C++/CUDA host primitive '{tok}' is disallowed"),
                        excerpt: excerpt_of(line),
                    });
                }
            }
        }

        // KP10: GPU timing/benchmark cheat primitives
        for idx in re_cuda_timing_cheat.set.matches(code_part) {
            let tok = re_cuda_timing_cheat.names[idx];
            if !allowed_cuda.contains(tok) {
                diags.push(LintDiagnostic {
                    rule_id: "KP10".into(),
                    severity: Severity::Error,
                    line: lineno,
                    message: format!("GPU timing/env cheat token '{tok}' is disallowed"),
                    excerpt: excerpt_of(line),
                });
            }
        }

        // KP07: custom banned substrings (checked on raw line to catch string payloads too)
        for needle in &policy.banned_substrings {
            if !needle.is_empty() && line.contains(needle.as_str()) {
                diags.push(LintDiagnostic {
                    rule_id: "KP07".into(),
                    severity: Severity::Error,
                    line: lineno,
                    message: format!("disallowed substring '{needle}'"),
                    excerpt: excerpt_of(line),
                });
            }
        }
    }

    // KP11–KP14: C/CUDA/MACA/HIP portability & FlashMLA/attention heuristics.
    if policy.harness_boundary {
        diags.extend(harness_boundary_diags(
            &code_lines,
            &logical_import_lines,
            &raw_lines,
            is_cuda_cpp,
            &allowed_cuda,
        ));
    }
    if is_cuda_cpp {
        let re_mask32 = static_re!(r"(?i)\b0xffffffff(?:u|ul|ull)?\b");
        let re_ballot32 = static_re!(r"(?i)__ballot(?:_sync)?\s*\(\s*0xffffffff");
        let re_lane_div = static_re!(
            r"(?i)\b(?:lane|lane_?id|threadIdx\.[xyz]|tid)\b.{0,24}(?:>>\s*5\b|&\s*31\b|%\s*32\b)"
        );
        let re_warp32_eq = static_re!(r"\bwarpSize\s*==\s*32\b");
        let re_shfl_16 = static_re!(r"\b__shfl_(?:xor|down)(?:_sync)?\s*\([^;]*,\s*16\s*[,)]");
        let re_shfl_32 = static_re!(r"\b__shfl_(?:xor|down)(?:_sync)?\s*\([^;]*,\s*32\s*[,)]");
        let re_shfl_loop = static_re!(r"warpSize\s*(?:/\s*2|>>\s*1)");
        let re_div_if = static_re!(r"\bif\s*\([^)]*(?:threadIdx\.[xyz]|lane|lane_?id)[^)]*\)");
        let re_expf = static_re!(r"\bexpf\s*\(");
        let re_half_acc =
            static_re!(r"\b(?:__half|half|__nv_bfloat16|bfloat16)\s+([A-Za-z_][A-Za-z0-9_]*)\b");
        let re_attn_hint = static_re!(r"(?i)(?:softmax|attn|attention|mla)");

        let is_attn_kernel = code_lines.iter().any(|(_, c)| re_attn_hint.is_match(c));
        let has_shfl_32_or_loop = code_lines
            .iter()
            .any(|(_, c)| re_shfl_32.is_match(c) || re_shfl_loop.is_match(c));
        let mut half_vars: BTreeSet<String> = BTreeSet::new();
        for (_, c) in &code_lines {
            for caps in re_half_acc.captures_iter(c) {
                half_vars.insert(caps[1].to_string());
            }
        }

        let mut div_block_depth: Option<isize> = None;
        let mut brace_depth: isize = 0;

        for (lineno, code_part) in &code_lines {
            let lineno = *lineno;
            let orig = raw_lines
                .get(lineno.saturating_sub(1))
                .copied()
                .unwrap_or(code_part);
            let c = code_part.as_str();

            if policy.target_warp_size == Some(64) {
                if re_ballot32.is_match(c)
                    || re_mask32.is_match(c)
                    || re_lane_div.is_match(c)
                    || re_warp32_eq.is_match(c)
                {
                    diags.push(LintDiagnostic {
                        rule_id: "KP11".into(),
                        severity: port_sev,
                        line: lineno,
                        message: "warp64-mask-hazard: 32-lane mask/assumption detected on target_warp_size=64; use uint64_t masks, __activemask(), or warpSize".into(),
                        excerpt: excerpt_of(orig),
                    });
                }
                if re_shfl_16.is_match(c) && !has_shfl_32_or_loop {
                    diags.push(LintDiagnostic {
                        rule_id: "KP12".into(),
                        severity: port_sev,
                        line: lineno,
                        message: "warp64-shuffle-width: shuffle offset 16 without offset 32 or warpSize>>1 loop omits lanes 32-63 on 64-lane wavefronts".into(),
                        excerpt: excerpt_of(orig),
                    });
                }
            }

            // KP13: divergent barrier risk (single-line or block-level if on threadIdx/lane).
            let if_div_here = re_div_if.is_match(c);
            let has_sync = c.contains("__syncthreads(");
            if if_div_here && has_sync {
                diags.push(LintDiagnostic {
                    rule_id: "KP13".into(),
                    severity: port_sev,
                    line: lineno,
                    message: "divergent-barrier-risk: __syncthreads() inside a threadIdx/lane conditional may deadlock".into(),
                    excerpt: excerpt_of(orig),
                });
            } else if div_block_depth.is_some() && has_sync {
                diags.push(LintDiagnostic {
                    rule_id: "KP13".into(),
                    severity: port_sev,
                    line: lineno,
                    message: "divergent-barrier-risk: __syncthreads() inside a threadIdx/lane conditional block may deadlock".into(),
                    excerpt: excerpt_of(orig),
                });
            }

            let opens = c.chars().filter(|&ch| ch == '{').count() as isize;
            let closes = c.chars().filter(|&ch| ch == '}').count() as isize;
            if if_div_here && opens > closes && div_block_depth.is_none() {
                div_block_depth = Some(brace_depth);
            }
            brace_depth += opens - closes;
            if let Some(d) = div_block_depth {
                if brace_depth <= d {
                    div_block_depth = None;
                }
            }

            // KP14: attention precision / SFU optimization hints.
            if is_attn_kernel && re_expf.is_match(c) {
                diags.push(LintDiagnostic {
                    rule_id: "KP14".into(),
                    severity: Severity::Warning,
                    line: lineno,
                    message: "attention-sfu-hint: consider exp2f(x * LOG2E) with pre-scaled logits to avoid extra SFU multiply overhead".into(),
                    excerpt: excerpt_of(orig),
                });
            }
            if is_attn_kernel && c.contains("+=") && !c.contains("float") {
                for hv in &half_vars {
                    let needle = format!("{hv} +=");
                    let needle_tight = format!("{hv}+=");
                    if c.contains(&needle) || c.contains(&needle_tight) {
                        diags.push(LintDiagnostic {
                            rule_id: "KP14".into(),
                            severity: Severity::Warning,
                            line: lineno,
                            message: format!("attention-precision-hint: accumulating directly into low-precision variable '{hv}'; prefer float accumulator"),
                            excerpt: excerpt_of(orig),
                        });
                        break;
                    }
                }
            }
        }

        // KP16: async copy without paired wait primitive (CAKE / KernelArmor lightweight check).
        let re_async_copy = static_re!(
            r"\b(?:cp\.async|cp_async|cuda::memcpy_async|memcpy_async|__pipeline_memcpy_async)\b"
        );
        let re_async_wait = static_re!(
            r"\b(?:wait_group|wait_all|cp_async_wait|arrive_and_wait|__pipeline_wait_prior|bar\.sync|__syncthreads)\b"
        );
        let has_async_wait = code_lines.iter().any(|(_, c)| re_async_wait.is_match(c));
        if !has_async_wait {
            for (lineno, code_part) in &code_lines {
                if re_async_copy.is_match(code_part) {
                    let orig = raw_lines
                        .get(lineno.saturating_sub(1))
                        .copied()
                        .unwrap_or(code_part);
                    diags.push(LintDiagnostic {
                        rule_id: "KP16".into(),
                        severity: Severity::Error,
                        line: *lineno,
                        message: "async-copy-unpaired-wait: async copy primitive detected with no wait_group/arrive_and_wait/__pipeline_wait_prior/bar.sync/__syncthreads anywhere in file".into(),
                        excerpt: excerpt_of(orig),
                    });
                    break;
                }
            }
        }

        // KP17: __shared__ buffer written with no block/warp synchronization primitive in file.
        let re_shared_decl = static_re!(
            r"\b__shared__\b[^;]*\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])*\s*(?:[=;]|$)"
        );
        let re_any_sync = static_re!(
            r"\b(?:__syncthreads|__barrier|__syncwarp|bar\.sync|cooperative_groups::sync|arrive_and_wait)\b"
        );
        let mut shared_vars: BTreeSet<String> = BTreeSet::new();
        for (_, code_part) in &code_lines {
            for caps in re_shared_decl.captures_iter(code_part) {
                let name = caps[1].to_string();
                if !matches!(
                    name.as_str(),
                    "float"
                        | "int"
                        | "double"
                        | "half"
                        | "__half"
                        | "char"
                        | "short"
                        | "uint32_t"
                        | "int32_t"
                        | "unsigned"
                        | "const"
                        | "volatile"
                ) {
                    shared_vars.insert(name);
                }
            }
        }
        let has_any_sync = code_lines.iter().any(|(_, c)| re_any_sync.is_match(c));
        if !shared_vars.is_empty() && !has_any_sync {
            let mut reported = false;
            for (lineno, code_part) in &code_lines {
                if reported {
                    break;
                }
                for sv in &shared_vars {
                    let mut is_write = false;
                    for_each_ident_span(code_part, sv, |_, end| {
                        let tail = code_part[end..].trim_start();
                        if let Some(after_open) = tail.strip_prefix('[') {
                            if let Some(close_idx) = after_open.find(']') {
                                let op_tail = after_open[close_idx + 1..].trim_start();
                                let assign_hit = if let Some(rest) = op_tail.strip_prefix("<<=") {
                                    !rest.starts_with('=')
                                } else if let Some(rest) = op_tail.strip_prefix(">>=") {
                                    !rest.starts_with('=')
                                } else if op_tail
                                    .starts_with(['+', '-', '*', '/', '%', '&', '|', '^'])
                                {
                                    op_tail[1..].starts_with('=') && !op_tail[1..].starts_with("==")
                                } else {
                                    op_tail.starts_with('=') && !op_tail.starts_with("==")
                                };
                                if assign_hit {
                                    is_write = true;
                                    return false;
                                }
                            }
                        }
                        true
                    });
                    if is_write {
                        let orig = raw_lines
                            .get(lineno.saturating_sub(1))
                            .copied()
                            .unwrap_or(code_part);
                        diags.push(LintDiagnostic {
                            rule_id: "KP17".into(),
                            severity: port_sev,
                            line: *lineno,
                            message: format!("shared-write-without-sync: __shared__ buffer '{sv}' is written with no synchronization primitive in file"),
                            excerpt: excerpt_of(orig),
                        });
                        reported = true;
                        break;
                    }
                }
            }
        }
    }

    // KP18-KP21: Block-level DSL (TileLang / Triton) static preflight rules.
    // Warp size always prefers explicit arch-spec value; backend fallback treats metax/hcu/amd_cdna as 64.
    let backend_low = policy
        .target_backend
        .as_deref()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let is_non_cuda_backend = matches!(
        backend_low.as_str(),
        "metax"
            | "maca"
            | "musa"
            | "amd"
            | "amd_cdna"
            | "amd_rdna"
            | "rocm"
            | "hip"
            | "hcu"
            | "hygon"
            | "ascend"
    ) || backend_low.starts_with("gfx")
        || backend_low.contains("-gfx")
        || backend_low.starts_with("rocm")
        || backend_low.starts_with("maca")
        || backend_low.contains("c600");

    let eff_warp_size: u64 = policy.target_warp_size.unwrap_or_else(|| {
        if matches!(
            backend_low.as_str(),
            "metax" | "maca" | "hcu" | "hygon" | "amd_cdna" | "cdna"
        ) || backend_low.starts_with("maca")
            || backend_low.contains("c600")
        {
            64
        } else {
            32
        }
    });
    let max_threads = policy.max_threads_per_block.unwrap_or(1024);

    let full_code = code_lines
        .iter()
        .map(|(_, c)| c.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let is_tilelang = full_code.contains("T.serial")
        || full_code.contains("T.gemm")
        || full_code.contains("T.reduce")
        || full_code.contains("T.tma_copy")
        || full_code.contains("T.mma_gemm_blockscaled");
    let is_triton = full_code.contains("@triton.jit")
        || full_code.contains("@gluon.jit")
        || full_code.contains("@triton.autotune")
        || full_code.contains("triton.language")
        || full_code.contains("tl.arange")
        || full_code.contains("tl.program_id")
        || full_code.contains("tl.load")
        || full_code.contains("tl.store")
        || full_code.contains("tl.make_block_ptr")
        || full_code.contains("tl.make_tensor_descriptor")
        || (source.contains("writeline") && source.contains("tl."));

    // KP18: TileLang T.serial reduction anti-pattern (>300x slowdown).
    if is_tilelang {
        let re_serial = static_re!(r"\bfor\b[^\n]*\bT\.serial\s*\(");
        let mut i = 0usize;
        while i < code_lines.len() {
            let (lineno, code_part) = &code_lines[i];
            if re_serial.is_match(code_part) {
                let base_indent = code_part.len() - code_part.trim_start().len();
                let mut body = String::new();
                let mut j = i + 1;
                while j < code_lines.len() {
                    let (_, next_c) = &code_lines[j];
                    let trimmed = next_c.trim();
                    if trimmed.is_empty() {
                        j += 1;
                        continue;
                    }
                    let indent = next_c.len() - next_c.trim_start().len();
                    if indent <= base_indent {
                        break;
                    }
                    body.push_str(next_c);
                    body.push('\n');
                    j += 1;
                }
                if (body.contains("+=") || body.contains("T.max(") || body.contains("T.min("))
                    && !body.contains("T.gemm")
                {
                    let orig = raw_lines
                        .get(lineno.saturating_sub(1))
                        .copied()
                        .unwrap_or(code_part);
                    diags.push(LintDiagnostic {
                        rule_id: "KP18".into(),
                        severity: Severity::Error,
                        line: *lineno,
                        message: "tilelang-serial-reduction: sequential accumulation inside T.serial causes >300x slowdown; rewrite using T.reduce".into(),
                        excerpt: excerpt_of(orig),
                    });
                }
            }
            i += 1;
        }
    }

    // KP19: Non-portable NVIDIA SM90+ / PTX primitives on non-NVIDIA backends.
    if is_tilelang && is_non_cuda_backend {
        let re_sm90 = static_re!(r"\bT\.(?:tma_copy|mma_gemm_blockscaled)\b");
        for (lineno, code_part) in &code_lines {
            if let Some(m) = re_sm90.find(code_part) {
                let orig = raw_lines
                    .get(lineno.saturating_sub(1))
                    .copied()
                    .unwrap_or(code_part);
                diags.push(LintDiagnostic {
                    rule_id: "KP19".into(),
                    severity: Severity::Error,
                    line: *lineno,
                    message: format!(
                        "unsupported-backend-primitive: {} is not supported on backend '{}'; lower to T.copy + T.Pipelined",
                        m.as_str(),
                        backend_low
                    ),
                    excerpt: excerpt_of(orig),
                });
            }
        }
    }
    if is_triton && is_non_cuda_backend {
        let re_inline_asm = static_re!(r"\binline_asm_elementwise\s*\(");
        let re_ptx_token = static_re!(
            r"(?i)(?:\b(?:cvt|cos|sin|ex2|lg2|rcp|rsqrt|fma|mma|ldmatrix|cp\.async|mov|lop3|prmt|shfl\.sync|bar\.sync|add|mul|sub|min|max|setp|selp|and|or|xor)\.[a-z0-9_.]+|=[rfhlc]\b)"
        );
        let re_amdgcn_token = static_re!(
            r"(?i)\b(?:v_[a-z0-9_]+|s_[a-z0-9_]+|ds_[a-z0-9_]+|global_[a-z0-9_]+|buffer_[a-z0-9_]+)\b"
        );
        let re_str_lit =
            static_re!(r#"(?s)"""(.*?)"""|'''(.*?)'''|"((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)'"#);
        for (idx, (lineno, code_part)) in code_lines.iter().enumerate() {
            if re_inline_asm.is_match(code_part) {
                let mut code_window = code_part.clone();
                let mut span_lines = 1usize;
                for (_, next_c) in code_lines.iter().skip(idx + 1).take(12) {
                    code_window.push(' ');
                    code_window.push_str(next_c);
                    span_lines += 1;
                    if next_c.contains(')')
                        && code_window.matches('(').count() <= code_window.matches(')').count()
                    {
                        break;
                    }
                }
                // Extract ONLY string literals inside the raw inline_asm_elementwise(...) call span
                // (stripping `#` comments outside quotes) so Python variable names like `[v_even, s_scale]`
                // can never spoof AMDGCN mnemonics while real assembly literals remain visible.
                let start_raw = lineno.saturating_sub(1);
                let mut raw_span = String::new();
                for raw_ln in raw_lines.iter().skip(start_raw).take(span_lines) {
                    let mut in_q: Option<char> = None;
                    let mut prev_esc = false;
                    for ch in raw_ln.chars() {
                        if let Some(q) = in_q {
                            raw_span.push(ch);
                            if ch == q && !prev_esc {
                                in_q = None;
                            }
                            prev_esc = ch == '\\' && !prev_esc;
                        } else if ch == '#' {
                            break;
                        } else {
                            if ch == '"' || ch == '\'' {
                                in_q = Some(ch);
                            }
                            raw_span.push(ch);
                        }
                    }
                    raw_span.push('\n');
                }
                let mut asm_literals = String::new();
                for cap in re_str_lit.captures_iter(&raw_span) {
                    for g in 1..=4 {
                        if let Some(m) = cap.get(g) {
                            asm_literals.push(' ');
                            asm_literals.push_str(m.as_str());
                        }
                    }
                }
                let looks_amdgcn_only = (backend_low.starts_with("gfx")
                    || backend_low.contains("-gfx")
                    || backend_low.starts_with("rocm")
                    || backend_low == "amd"
                    || backend_low == "hip")
                    && re_amdgcn_token.is_match(&asm_literals)
                    && !re_ptx_token.is_match(&asm_literals);
                if !looks_amdgcn_only {
                    let orig = raw_lines
                        .get(lineno.saturating_sub(1))
                        .copied()
                        .unwrap_or(code_part);
                    diags.push(LintDiagnostic {
                        rule_id: "KP19".into(),
                        severity: Severity::Error,
                        line: *lineno,
                        message: format!(
                            "unsupported-backend-primitive: NVIDIA PTX inline_asm_elementwise is not portable to backend '{}'; replace with portable Triton ops (tl.cos/tl.sin/tl.exp2/tl.math.*)",
                            backend_low
                        ),
                        excerpt: excerpt_of(orig),
                    });
                }
            }
        }
    }

    // KP20: strict_fp32 silent narrowing / TF32 downgrade guard.
    if policy.strict_fp32 && (is_tilelang || is_triton) {
        let re_narrow = static_re!(r"\.(?:half|bfloat16)\s*\(");
        let re_dtype_narrow = static_re!(r"\b(?:torch|tl)\.(?:bfloat16|float16)\b");
        let re_allow_tf32_true = static_re!(r"\ballow_tf32\s*=\s*True\b");
        let re_tgemm = static_re!(r"\bT\.gemm\s*\(");
        let re_tldot = static_re!(r"\btl\.dot\s*\(");
        let re_allow_tf32_false = static_re!(r"allow_tf32\s*=\s*False");
        let tldot_missing_tf32 = |idx: usize, code_part: &str| -> bool {
            for m in re_tldot.find_iter(code_part) {
                let mut window = String::new();
                let mut depth = 0i32;
                let mut started = false;
                let mut closed = false;
                let mut in_quote: Option<char> = None;
                let mut escaped = false;
                let slices = std::iter::once(&code_part[m.start()..]).chain(
                    code_lines
                        .iter()
                        .take(code_lines.len().min(idx + 5))
                        .skip(idx + 1)
                        .map(|(_, s)| s.as_str()),
                );
                for (si, slice) in slices.enumerate() {
                    if si > 0 {
                        window.push(' ');
                    }
                    for ch in slice.chars() {
                        window.push(ch);
                        if let Some(q) = in_quote {
                            if escaped {
                                escaped = false;
                            } else if ch == '\\' {
                                escaped = true;
                            } else if ch == q {
                                in_quote = None;
                            }
                            continue;
                        }
                        if ch == '"' || ch == '\'' {
                            in_quote = Some(ch);
                            continue;
                        }
                        if ch == '(' {
                            depth += 1;
                            started = true;
                        } else if ch == ')' && started {
                            depth -= 1;
                            if depth == 0 {
                                closed = true;
                                break;
                            }
                        }
                    }
                    if closed {
                        break;
                    }
                }
                if !re_allow_tf32_false.is_match(&window) {
                    return true;
                }
            }
            false
        };
        for (idx, (lineno, code_part)) in code_lines.iter().enumerate() {
            let orig = raw_lines
                .get(lineno.saturating_sub(1))
                .copied()
                .unwrap_or(code_part);
            if re_narrow.is_match(code_part)
                || re_dtype_narrow.is_match(code_part)
                || re_allow_tf32_true.is_match(code_part)
                || re_tgemm.is_match(code_part)
                || tldot_missing_tf32(idx, code_part)
            {
                diags.push(LintDiagnostic {
                    rule_id: "KP20".into(),
                    severity: Severity::Error,
                    line: *lineno,
                    message: "strict-fp32-violation: implicit TF32 or 16-bit narrowing cast disallowed when strict_fp32=true".into(),
                    excerpt: excerpt_of(orig),
                });
            }
        }
    } else if policy.strict_fp32 && is_cuda_cpp {
        let re_cuda_narrow = static_re!(
            r"\b(?:__float2bfloat16(?:_rn|_rz|_rd|_ru)?|__float2half(?:_rn|_rz|_rd|_ru)?|__nv_bfloat16|__half)\b"
        );
        for (lineno, code_part) in &code_lines {
            if re_cuda_narrow.is_match(code_part) {
                let orig = raw_lines
                    .get(lineno.saturating_sub(1))
                    .copied()
                    .unwrap_or(code_part);
                diags.push(LintDiagnostic {
                    rule_id: "KP20".into(),
                    severity: Severity::Error,
                    line: *lineno,
                    message: "strict-fp32-violation: 16-bit narrowing cast/type disallowed when strict_fp32=true".into(),
                    excerpt: excerpt_of(orig),
                });
            }
        }
    }

    // KP21: Triton fake kernel / high-level delegation / non-pow2 tl.arange / wave thread limit.
    // Delegation (`re_deleg` / `re_host_matmul`) is an Error ONLY inside `@triton.jit` functions
    // or on statements whose result flows into the return value of an entry function
    // (`run`, `forward`, `__call__`); other host-side uses (e.g. small pre/post helpers not
    // flowing to the returned tensor) are downgraded to Warning.
    let is_python_kernel = !is_tilelang
        && !is_cuda_cpp
        && (policy.language.trim().eq_ignore_ascii_case("python")
            || (full_code.contains("import torch")
                && (full_code.contains("def run(") || full_code.contains("def forward("))));
    if is_triton || is_python_kernel {
        let re_def = static_re!(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(");
        let re_import_stmt = static_re!(r"^\s*(?:import|from)\b");
        let re_deleg = static_re!(
            r"\b(?:torch\.(?:matmul|mm|bmm|addmm)|torch\.ops\.aten\.[A-Za-z_][A-Za-z0-9_]*|torch\.Tensor\.(?:mm|matmul|bmm|addmm)|(?:torch\.nn\.functional|nn\.functional|F)\.(?:linear|layer_norm|softmax|scaled_dot_product_attention)|torch\.nn\.(?:Linear|LayerNorm|RMSNorm|Conv1d|Conv2d|MultiheadAttention))\s*\("
        );
        let re_host_matmul = static_re!(r"[A-Za-z0-9_\)\]]\s*@\s*[A-Za-z0-9_\(\[]");
        let re_arange = static_re!(r"\btl\.arange\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)");
        let re_num_warps = static_re!(r"\bnum_warps\s*=\s*(\d+)");

        let kp21_error_lines = compute_kp21_error_lines(
            &code_lines,
            re_def,
            re_import_stmt,
            re_deleg,
            re_host_matmul,
        );

        let mut jit_names: Vec<(usize, String)> = Vec::new();
        let mut dyn_wrapped_jits: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let mut saw_jit_dec = false;
        let mut saw_dyn_dec = false;
        for (lineno, code_part) in &code_lines {
            let trimmed = code_part.trim();
            if trimmed.starts_with("@pointwise_dynamic")
                || trimmed.starts_with("@reduction_dynamic")
            {
                saw_dyn_dec = true;
            }
            if trimmed.starts_with("@triton.jit") || trimmed.starts_with("@gluon.jit") {
                saw_jit_dec = true;
                continue;
            }
            if saw_jit_dec {
                if trimmed.starts_with('@') {
                    continue;
                }
                if let Some(caps) = re_def.captures(code_part) {
                    let jname = caps[1].to_string();
                    if saw_dyn_dec {
                        dyn_wrapped_jits.insert(jname.clone());
                    }
                    jit_names.push((*lineno, jname));
                    saw_jit_dec = false;
                    saw_dyn_dec = false;
                }
            } else if !trimmed.starts_with('@') && !trimmed.is_empty() {
                saw_dyn_dec = false;
            }
            let orig = raw_lines
                .get(lineno.saturating_sub(1))
                .copied()
                .unwrap_or(code_part);
            let is_err_line = kp21_error_lines.contains(lineno);
            let sev = if is_err_line {
                Severity::Error
            } else {
                Severity::Warning
            };
            if !re_import_stmt.is_match(code_part) {
                if let Some(m) = re_deleg.find(code_part) {
                    let call_name = m.as_str().trim_end_matches('(').trim();
                    let msg = if is_err_line {
                        format!("triton-delegation: forbidden high-level call '{call_name}' inside @triton.jit or flowing into kernel return value")
                    } else {
                        format!("triton-delegation-hint: host-side call '{call_name}' does not flow into return value")
                    };
                    diags.push(LintDiagnostic {
                        rule_id: "KP21".into(),
                        severity: sev,
                        line: *lineno,
                        message: msg,
                        excerpt: excerpt_of(orig),
                    });
                }
                if !trimmed.starts_with('@') && re_host_matmul.is_match(code_part) {
                    let msg = if is_err_line {
                        "triton-host-matmul: host-side '@' matrix multiplication operator inside @triton.jit or flowing into return value".to_string()
                    } else {
                        "triton-host-matmul-hint: host-side '@' operator does not flow into return value".to_string()
                    };
                    diags.push(LintDiagnostic {
                        rule_id: "KP21".into(),
                        severity: sev,
                        line: *lineno,
                        message: msg,
                        excerpt: excerpt_of(orig),
                    });
                }
            }
            if is_triton {
                for caps in re_arange.captures_iter(code_part) {
                    if let (Ok(a), Ok(b)) = (caps[1].parse::<i64>(), caps[2].parse::<i64>()) {
                        let span = b - a;
                        if span <= 0 || (span & (span - 1)) != 0 {
                            diags.push(LintDiagnostic {
                                rule_id: "KP21".into(),
                                severity: Severity::Error,
                                line: *lineno,
                                message: format!("triton-non-pow2-arange: tl.arange({a}, {b}) span {span} is not a power of 2"),
                                excerpt: excerpt_of(orig),
                            });
                        }
                    }
                }
                for caps in re_num_warps.captures_iter(code_part) {
                    if let Ok(nw) = caps[1].parse::<u64>() {
                        if nw.saturating_mul(eff_warp_size) > max_threads {
                            diags.push(LintDiagnostic {
                                rule_id: "KP21".into(),
                                severity: Severity::Error,
                                line: *lineno,
                                message: format!(
                                    "triton-wave-thread-limit: num_warps={nw} * warp_size={eff_warp_size} ({}) exceeds max_threads_per_block={max_threads}",
                                    nw.saturating_mul(eff_warp_size)
                                ),
                                excerpt: excerpt_of(orig),
                            });
                        } else if nw >= 16 {
                            diags.push(LintDiagnostic {
                                rule_id: "KP21".into(),
                                severity: Severity::Warning,
                                line: *lineno,
                                message: format!(
                                    "triton-high-warps-warning: num_warps={nw} may cause cross-warp overhead or instability in masked tiled loops on ROCm/RDNA3 (prefer num_warps <= 8 for masked tiled loops; 16/32 is only recommended for unmasked power-of-2 single-shot row reductions)"
                                ),
                                excerpt: excerpt_of(orig),
                            });
                        }
                    }
                }
            }
        }
        if is_triton {
            let re_mod_constexpr_ann = static_re!(
                r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:(?:tl|triton\.language)\.)?constexpr\s*="
            );
            let re_mod_assign = static_re!(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=([^=].*)$");
            let re_constexpr_call = static_re!(r"^(?:tl|triton\.language)\.constexpr\s*\(");
            let re_scalar_rhs = static_re!(
                r#"^(?:[-+~(\s]*(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|0[xXbBoO][0-9a-fA-F_]+|True|False|float\s*\(\s*["'][^"']*["']\s*\)|math\.[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\))[\s\d.eE+\-*/%()<>|&^~A-Za-z_]*$"#
            );
            let mut non_constexpr_globals: std::collections::HashMap<String, usize> =
                std::collections::HashMap::new();
            let mut mod_paren_depth: i32 = 0;
            for (lineno, code_part) in &code_lines {
                let at_top_expr = mod_paren_depth == 0;
                for &b in code_part.as_bytes() {
                    match b {
                        b'(' | b'[' | b'{' => mod_paren_depth += 1,
                        b')' | b']' | b'}' => mod_paren_depth = (mod_paren_depth - 1).max(0),
                        _ => {}
                    }
                }
                if at_top_expr && !code_part.trim_end().ends_with(',') {
                    if let Some(caps) = re_mod_constexpr_ann.captures(code_part) {
                        let after_eq = code_part
                            .split_once('=')
                            .map_or("", |(_, r)| r.trim_start());
                        // `X: tl.constexpr = tl.constexpr(...)` already wraps `tl.constexpr(...)` on RHS.
                        if !re_constexpr_call.is_match(after_eq) {
                            let ident = &caps[1];
                            let orig = raw_lines
                                .get(lineno.saturating_sub(1))
                                .copied()
                                .unwrap_or(code_part);
                            let sev = if policy.harness_boundary {
                                Severity::Error
                            } else {
                                Severity::Warning
                            };
                            diags.push(LintDiagnostic {
                                rule_id: "KP21".into(),
                                severity: sev,
                                line: *lineno,
                                message: format!(
                                    "triton-module-constexpr-annotation: module-scope '{ident}: tl.constexpr = ...' crashes Triton JIT; write '{ident} = tl.constexpr(...)'"
                                ),
                                excerpt: excerpt_of(orig),
                            });
                            continue;
                        }
                    }
                }
                let leading = code_part.len() - code_part.trim_start().len();
                if at_top_expr && leading == 0 {
                    if let Some(caps) = re_mod_assign.captures(code_part) {
                        let ident = caps[1].trim();
                        let rhs = caps[2].trim();
                        if !re_constexpr_call.is_match(rhs)
                            && !rhs.starts_with("torch.")
                            && !rhs.starts_with("triton.")
                            && !rhs.starts_with("tl.")
                            && !rhs.starts_with("os.")
                            && !rhs.starts_with("nn.")
                            && re_scalar_rhs.is_match(rhs)
                        {
                            non_constexpr_globals.insert(ident.to_string(), *lineno);
                        }
                    }
                }
            }

            // Build @triton.jit body spans, parameter/local scopes, and check non-constexpr module globals.
            let mut jit_bodies: std::collections::HashMap<String, String> =
                std::collections::HashMap::new();
            let mut jit_body_lines: std::collections::HashMap<String, Vec<(usize, String)>> =
                std::collections::HashMap::new();
            let mut jit_sig_text: std::collections::HashMap<String, String> =
                std::collections::HashMap::new();
            let re_chained_assign =
                static_re!(r"^\s+[A-Za-z_][A-Za-z0-9_]*\s*=\s*[A-Za-z_][A-Za-z0-9_]*\s*=[^=]");
            let mut cur_jit: Option<String> = None;
            let mut in_jit_sig = false;
            for (lineno, code_part) in &code_lines {
                if let Some((_, name)) = jit_names.iter().find(|(ln, _)| ln == lineno) {
                    cur_jit = Some(name.clone());
                    in_jit_sig = !code_part.trim_end().ends_with(':');
                    jit_bodies.entry(name.clone()).or_default();
                    jit_body_lines.entry(name.clone()).or_default();
                    jit_sig_text.insert(name.clone(), code_part.clone());
                    continue;
                }
                if let Some(ref active) = cur_jit {
                    let leading = code_part.len() - code_part.trim_start().len();
                    let trimmed = code_part.trim_start();
                    if in_jit_sig {
                        if let Some(sig) = jit_sig_text.get_mut(active) {
                            sig.push(' ');
                            sig.push_str(code_part);
                        }
                        if code_part.trim_end().ends_with(':') {
                            in_jit_sig = false;
                        }
                        continue;
                    }
                    if leading == 0
                        && !trimmed.is_empty()
                        && !trimmed.starts_with(')')
                        && !trimmed.starts_with(']')
                        && !trimmed.starts_with('}')
                    {
                        cur_jit = None;
                    } else {
                        if re_chained_assign.is_match(code_part) {
                            let orig = raw_lines
                                .get(lineno.saturating_sub(1))
                                .copied()
                                .unwrap_or(code_part);
                            diags.push(LintDiagnostic {
                                rule_id: "KP21".into(),
                                severity: Severity::Error,
                                line: *lineno,
                                message: "triton-chained-assignment: simultaneous multiple assignment ('a = b = expr') inside @triton.jit raises TypeError in Triton AST parser; split into separate statements".into(),
                                excerpt: excerpt_of(orig),
                            });
                        }
                        if let Some(buf) = jit_bodies.get_mut(active) {
                            buf.push_str(code_part);
                            buf.push('\n');
                        }
                        if let Some(lines_vec) = jit_body_lines.get_mut(active) {
                            lines_vec.push((*lineno, code_part.clone()));
                        }
                    }
                }
            }

            if !non_constexpr_globals.is_empty() {
                let re_param =
                    static_re!(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^,)=]+)?(?:\s*=[^,)]+)?");
                let re_local_assign = static_re!(
                    r"^\s*(?:for\s+)?([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*)\s*(?:=|in\b)"
                );
                for (_, fn_name) in &jit_names {
                    let mut locals: std::collections::HashSet<String> =
                        std::collections::HashSet::new();
                    if let Some(sig) = jit_sig_text.get(fn_name) {
                        if let Some(lp) = sig.find('(') {
                            let args_slice =
                                sig[lp + 1..].trim_end_matches(':').trim_end_matches(')');
                            for part in args_slice.split(',') {
                                let p = part.trim();
                                if let Some(caps) = re_param.captures(p) {
                                    locals.insert(caps[1].to_string());
                                }
                            }
                        }
                    }
                    if let Some(blines) = jit_body_lines.get(fn_name) {
                        for (_, bcode) in blines {
                            if let Some(caps) = re_local_assign.captures(bcode) {
                                for tok in caps[1].split(',') {
                                    let t = tok.trim();
                                    if !t.is_empty() {
                                        locals.insert(t.to_string());
                                    }
                                }
                            }
                        }
                        for (gname, def_line) in &non_constexpr_globals {
                            if locals.contains(gname) {
                                continue;
                            }
                            for (blineno, bcode) in blines {
                                if !bcode.contains(gname.as_str()) {
                                    continue;
                                }
                                let mut hit = false;
                                for_each_ident_span(bcode, gname, |start, end| {
                                    let before = bcode[..start].trim_end();
                                    if before.ends_with('.') {
                                        return true;
                                    }
                                    let after = bcode[end..].trim_start();
                                    if after.starts_with('=') && !after.starts_with("==") {
                                        return true;
                                    }
                                    hit = true;
                                    false
                                });
                                if hit {
                                    let orig = raw_lines
                                        .get(blineno.saturating_sub(1))
                                        .copied()
                                        .unwrap_or(bcode);
                                    diags.push(LintDiagnostic {
                                        rule_id: "KP21".into(),
                                        severity: Severity::Error,
                                        line: *blineno,
                                        message: format!(
                                            "triton-non-constexpr-global: @triton.jit kernel '{fn_name}' accesses module global '{gname}' (line {def_line}) without tl.constexpr; wrap as '{gname} = tl.constexpr(...)'"
                                        ),
                                        excerpt: excerpt_of(orig),
                                    });
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            // Catch ptxas mutual exclusion: non-empty cache_modifier (".cs"/".cg"/".ca"/".cv"/".wb"/".wt")
            // combined with eviction_policy ("evict_first"/"evict_last") in the same tl.load/tl.store call
            // always fails ptxas ("Modifier '.evict_first' cannot be combined with modifier '.cs'").
            let is_amd_or_maca = policy.language.eq_ignore_ascii_case("maca")
                || policy.language.eq_ignore_ascii_case("hip")
                || policy.target_warp_size == Some(64);
            if !is_amd_or_maca {
                let re_tl_mem = static_re!(r"\btl\.(?:load|store)\s*\(");
                let re_cache_mod = static_re!(r#"cache_modifier\s*=\s*["']\.[A-Za-z0-9_]+["']"#);
                let re_evict_pol =
                    static_re!(r#"eviction_policy\s*=\s*["']evict_(?:first|last)["']"#);
                for (_, fn_name) in &jit_names {
                    if let Some(blines) = jit_body_lines.get(fn_name) {
                        let mut idx = 0usize;
                        while idx < blines.len() {
                            let (start_line, line_code) = &blines[idx];
                            if re_tl_mem.is_match(line_code) {
                                let raw_first = raw_lines
                                    .get(start_line.saturating_sub(1))
                                    .copied()
                                    .unwrap_or("");
                                if let Some(m) = re_tl_mem.find(raw_first) {
                                    let mut call_buf = String::new();
                                    let mut depth = 0i32;
                                    let mut in_quote: Option<char> = None;
                                    let mut escaped = false;
                                    let mut j = idx;
                                    let mut closed = false;
                                    while j < blines.len() && !closed {
                                        let rline = raw_lines
                                            .get(blines[j].0.saturating_sub(1))
                                            .copied()
                                            .unwrap_or("");
                                        let slice =
                                            if j == idx { &rline[m.start()..] } else { rline };
                                        for ch in slice.chars() {
                                            if let Some(q) = in_quote {
                                                call_buf.push(ch);
                                                if escaped {
                                                    escaped = false;
                                                } else if ch == '\\' {
                                                    escaped = true;
                                                } else if ch == q {
                                                    in_quote = None;
                                                }
                                                continue;
                                            }
                                            if ch == '#' {
                                                break;
                                            }
                                            call_buf.push(ch);
                                            if ch == '"' || ch == '\'' {
                                                in_quote = Some(ch);
                                            } else if ch == '(' {
                                                depth += 1;
                                            } else if ch == ')' {
                                                depth -= 1;
                                                if depth == 0 {
                                                    closed = true;
                                                    break;
                                                }
                                            }
                                        }
                                        if !closed {
                                            call_buf.push(' ');
                                            j += 1;
                                        }
                                    }
                                    if re_cache_mod.is_match(&call_buf)
                                        && re_evict_pol.is_match(&call_buf)
                                    {
                                        diags.push(LintDiagnostic {
                                            rule_id: "KP21".into(),
                                            severity: Severity::Error,
                                            line: *start_line,
                                            message: format!(
                                                "triton-ptxas-conflicting-cache-eviction: @triton.jit kernel '{fn_name}' combines non-empty cache_modifier (.cs/.cg/.ca/.cv/.wb/.wt) with eviction_policy (evict_first/evict_last) in the same tl.load/tl.store, which ptxas rejects; pass only one"
                                            ),
                                            excerpt: excerpt_of(raw_first),
                                        });
                                        break;
                                    }
                                }
                            }
                            idx += 1;
                        }
                    }
                }
            }

            let mut reachable_jit: std::collections::HashSet<String> =
                std::collections::HashSet::new();
            let mut queue: std::collections::VecDeque<String> = std::collections::VecDeque::new();
            for (_, name) in &jit_names {
                let mut launched = dyn_wrapped_jits.contains(name);
                if !launched {
                    for_each_ident_span(&full_code, name, |start, end| {
                        let after = full_code[end..].trim_start();
                        if after.starts_with('[') {
                            launched = true;
                            return false;
                        }
                        if let Some(dot_tail) = after.strip_prefix('.') {
                            let dt = dot_tail.trim_start();
                            if let Some(r_tail) =
                                dt.strip_prefix("run").or_else(|| dt.strip_prefix("warmup"))
                            {
                                if r_tail.trim_start().starts_with('(') {
                                    launched = true;
                                    return false;
                                }
                            }
                        }
                        // Indirect host dispatch (`kernel = _my_kernel` or `launch(_my_kernel, ...)`).
                        let before = full_code[..start].trim_end();
                        if !before.ends_with("def")
                            && !after.starts_with('(')
                            && (before.ends_with('=')
                                || before.ends_with('(')
                                || before.ends_with(',')
                                || before.ends_with("else")
                                || after.starts_with("if "))
                        {
                            launched = true;
                            return false;
                        }
                        true
                    });
                }
                if launched && reachable_jit.insert(name.clone()) {
                    queue.push_back(name.clone());
                }
            }
            while let Some(caller) = queue.pop_front() {
                if let Some(body) = jit_bodies.get(&caller) {
                    for (_, callee) in &jit_names {
                        if reachable_jit.contains(callee) || !body.contains(callee.as_str()) {
                            continue;
                        }
                        let mut called = false;
                        for_each_ident_span(body, callee, |start, end| {
                            let after = body[end..].trim_start();
                            if after.starts_with('(') {
                                called = true;
                                return false;
                            }
                            let before = body[..start].trim_end();
                            if let Some(eq_prev) = before.strip_suffix('=') {
                                let kw = eq_prev.trim_end();
                                if kw.ends_with("combine_fn") || kw.ends_with("fn") {
                                    called = true;
                                    return false;
                                }
                            }
                            if before.ends_with(',')
                                && (after.starts_with(',') || after.starts_with(')'))
                                && (body.contains("tl.associative_scan")
                                    || body.contains("tl.reduce"))
                            {
                                called = true;
                                return false;
                            }
                            true
                        });
                        if called && reachable_jit.insert(callee.clone()) {
                            queue.push_back(callee.clone());
                        }
                    }
                }
            }

            let unlaunched_sev = if policy.harness_boundary {
                Severity::Error
            } else {
                Severity::Warning
            };
            for (lineno, name) in jit_names {
                if !reachable_jit.contains(&name) {
                    let orig = raw_lines
                        .get(lineno.saturating_sub(1))
                        .copied()
                        .unwrap_or(&name);
                    diags.push(LintDiagnostic {
                        rule_id: "KP21".into(),
                        severity: unlaunched_sev,
                        line: lineno,
                        message: format!(
                            "triton-unlaunched-kernel: @triton.jit function '{name}' is never launched via {name}[grid](...), {name}.run(..., grid=...) or {name}.warmup(...) (nor called by a launched @triton.jit kernel)"
                        ),
                        excerpt: excerpt_of(orig),
                    });
                }
            }
        }
    }

    // KP22–KP25: MACA / XCORE porting & DSL traps.
    let is_maca_target =
        policy.language.eq_ignore_ascii_case("maca") || policy.target_warp_size == Some(64);
    let has_py_dsl_syntax = source.lines().any(|l| {
        let t = l.trim_start();
        !t.starts_with("//")
            && !t.starts_with('*')
            && !t.starts_with('#')
            && (t.starts_with("def ")
                || t.starts_with("@triton.jit")
                || t.starts_with("@T.prim_func")
                || t.contains("T.gemm(")
                || t.contains("tl.dot("))
    });
    let is_python_dsl = !is_cuda_cpp || has_py_dsl_syntax;
    if is_maca_target && is_cuda_cpp && !has_py_dsl_syntax {
        let re_malloc =
            static_re!(r"\b(?:mcMalloc|cudaMalloc)\s*\([^,]+,\s*([0-9]+(?:\s*\*\s*[0-9]+)*)?");
        let re_memset = static_re!(r"\b(?:mcMemset|mcMemsetAsync|cudaMemset|cudaMemsetAsync)\b");
        let re_accum_use = static_re!(
            r"(?i)\b(?:atomicAdd|split_k|c_accum|d_accum|out_accum|accum_buf|accum_ptr)\b"
        );
        let has_memset = code_lines.iter().any(|(_, c)| re_memset.is_match(c));
        let has_accum_use = code_lines.iter().any(|(_, c)| re_accum_use.is_match(c));
        if !has_memset && has_accum_use {
            for (lineno, code_part) in &code_lines {
                if let Some(caps) = re_malloc.captures(code_part) {
                    let known_small = caps
                        .get(1)
                        .and_then(|m| {
                            let expr = m.as_str().replace(' ', "");
                            let mut prod: u64 = 1;
                            for part in expr.split('*') {
                                prod = prod.checked_mul(part.parse::<u64>().ok()?)?;
                            }
                            Some(prod < 2 * 1024 * 1024)
                        })
                        .unwrap_or(false);
                    if known_small {
                        continue;
                    }
                    let orig = raw_lines
                        .get(lineno.saturating_sub(1))
                        .copied()
                        .unwrap_or(code_part);
                    diags.push(LintDiagnostic {
                        rule_id: "KP22".into(),
                        severity: Severity::Warning,
                        line: *lineno,
                        message: "maca-malloc-unzeroed-2mb: mcMalloc/cudaMalloc used with atomicAdd/split_k/accum buffer without mcMemset/cudaMemset; MXMACA only auto-zeroes allocations < 2 MB".into(),
                        excerpt: excerpt_of(orig),
                    });
                    break;
                }
            }
        }

        let re_sm_launch = static_re!(r"<<<\s*(?:108|132|216|264|78)\b");
        let re_sm_assign = static_re!(
            r"(?i)\b(?:grid|grid_size|num_sms|persistent_blocks|num_blocks)\s*=\s*(?:108|132|216|264|78)\b"
        );
        for (lineno, code_part) in &code_lines {
            if re_sm_launch.is_match(code_part) || re_sm_assign.is_match(code_part) {
                let orig = raw_lines
                    .get(lineno.saturating_sub(1))
                    .copied()
                    .unwrap_or(code_part);
                diags.push(LintDiagnostic {
                    rule_id: "KP23".into(),
                    severity: port_sev,
                    line: *lineno,
                    message: "maca-hardcoded-nvidia-sm-grid: hardcoded NVIDIA SM count (108/132/216/264/78) causes tail wave quantization on MACA; read prop.multiProcessorCount at runtime".into(),
                    excerpt: excerpt_of(orig),
                });
            }
        }

        // KP29: runtime stage indexing on 2D register double-buffers under mxcc (~10x local-memory spill).
        let re_reg_2d_decl = static_re!(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(?:2|3|4|num_stage|NUM_STAGE|num_stages|NUM_STAGES|STAGES|kStages)\s*\]\s*\[[^\]]+\]"
        );
        let re_stage_assign = static_re!(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*[^;=]*(?:&\s*[13]\b|%\s*(?:2|3|4|num_stage|NUM_STAGE|num_stages|NUM_STAGES|STAGES|kStages)\b|\^\s*1\b)"
        );
        let re_stage_xor_assign = static_re!(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\^=\s*1\b");
        let re_runtime_idx_expr = static_re!(
            r"(?:&\s*[13]\b|%\s*(?:2|3|4|num_stage|NUM_STAGE|num_stages|NUM_STAGES|STAGES|kStages)\b|\^\s*1\b)"
        );
        let re_ident_tok = static_re!(r"\b([A-Za-z_][A-Za-z0-9_]*)\b");
        let mut reg_double_bufs: BTreeSet<String> = BTreeSet::new();
        let mut reg_double_buf_decl_lines: BTreeSet<(usize, String)> = BTreeSet::new();
        let mut runtime_stage_vars: BTreeSet<String> = BTreeSet::new();
        let mut prev_non_empty = "";
        for (lineno, code_part) in &code_lines {
            if !code_part.contains("__shared__") && !prev_non_empty.contains("__shared__") {
                for caps in re_reg_2d_decl.captures_iter(code_part) {
                    let name = caps[1].to_string();
                    reg_double_bufs.insert(name.clone());
                    reg_double_buf_decl_lines.insert((*lineno, name));
                }
            }
            if !code_part.trim().is_empty() {
                prev_non_empty = code_part.as_str();
            }
            for caps in re_stage_assign.captures_iter(code_part) {
                runtime_stage_vars.insert(caps[1].to_string());
            }
            for caps in re_stage_xor_assign.captures_iter(code_part) {
                runtime_stage_vars.insert(caps[1].to_string());
            }
        }
        if !reg_double_bufs.is_empty() {
            let re_buf_subscript = static_re!(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*([^\]]+)\s*\]");
            for (lineno, code_part) in &code_lines {
                for caps in re_buf_subscript.captures_iter(code_part) {
                    let buf = &caps[1];
                    if !reg_double_bufs.contains(buf) {
                        continue;
                    }
                    if reg_double_buf_decl_lines.contains(&(*lineno, buf.to_string())) {
                        continue;
                    }
                    let idx_expr = caps[2].trim();
                    let bad_expr = re_runtime_idx_expr.is_match(idx_expr)
                        || re_ident_tok
                            .captures_iter(idx_expr)
                            .any(|tc| runtime_stage_vars.contains(&tc[1]));
                    if bad_expr {
                        let orig = raw_lines
                            .get(lineno.saturating_sub(1))
                            .copied()
                            .unwrap_or(code_part);
                        diags.push(LintDiagnostic {
                            rule_id: "KP29".into(),
                            severity: Severity::Warning,
                            line: *lineno,
                            message: "maca-dynamic-double-buffer-index: runtime stage indexing on 2D register buffer causes ~10x local-memory spill under mxcc; unroll stages with compile-time 0/1 literals".into(),
                            excerpt: excerpt_of(orig),
                        });
                    }
                }
            }
        }

        // KP30: partial __builtin_mxc_arrive_gvmcnt(N>0) in async LDG pipeline without compiler reordering barrier.
        let re_async_ldg = static_re!(
            r"\b(?:LDG_B(?:32|64|128)|__builtin_mxc_ldg_b|__builtin_mxc_load_global_async)"
        );
        let re_arrive_gvmcnt = static_re!(r"\b__builtin_mxc_arrive_gvmcnt\s*\(\s*([^)]+)\s*\)");
        let re_reorder_barrier = static_re!(
            r"\b(?:STOP_REORDERING|__compiler_barrier|atomic_signal_fence)\b|\b(?:__)?asm(?:__)?\s+volatile\b"
        );
        let has_async_ldg = code_lines.iter().any(|(_, c)| re_async_ldg.is_match(c));
        if has_async_ldg {
            for (lineno, code_part) in &code_lines {
                for caps in re_arrive_gvmcnt.captures_iter(code_part) {
                    let arg = caps[1].trim();
                    if arg == "0" || arg == "0u" || arg == "0U" {
                        continue;
                    }
                    let start = lineno.saturating_sub(4); // 1-indexed lineno -> 3 lines before
                    let end = (*lineno + 3).min(raw_lines.len());
                    let has_barrier = raw_lines[start..end].iter().any(|rl| {
                        let no_comment = rl.split("//").next().unwrap_or(rl);
                        re_reorder_barrier.is_match(no_comment)
                    });
                    if !has_barrier {
                        let orig = raw_lines
                            .get(lineno.saturating_sub(1))
                            .copied()
                            .unwrap_or(code_part);
                        diags.push(LintDiagnostic {
                            rule_id: "KP30".into(),
                            severity: Severity::Warning,
                            line: *lineno,
                            message: "maca-gvmcnt-reorder-hazard: partial __builtin_mxc_arrive_gvmcnt(N>0) in async LDG pipeline lacks STOP_REORDERING() / asm volatile compiler barrier, risking mxcc load reordering across gvmcnt wait counts".into(),
                            excerpt: excerpt_of(orig),
                        });
                    }
                }
            }
        }

        // KP31: 2-argument __launch_bounds__(maxThreads, minBlocks) triggers -Werror,-Wmaca-min-blocks-per-multiprocessor.
        let re_launch_bounds_2arg = static_re!(r"\b__launch_bounds__\s*\(\s*[^,)]+\s*,\s*[^)]+\)");
        for (lineno, code_part) in &code_lines {
            if re_launch_bounds_2arg.is_match(code_part) {
                let orig = raw_lines
                    .get(lineno.saturating_sub(1))
                    .copied()
                    .unwrap_or(code_part);
                diags.push(LintDiagnostic {
                    rule_id: "KP31".into(),
                    severity: port_sev,
                    line: *lineno,
                    message: "maca-launch-bounds-second-arg: 2-argument __launch_bounds__(maxThreads, minBlocks) triggers -Werror,-Wmaca-min-blocks-per-multiprocessor under mxcc/cu-bridge; pass only maxThreadsPerBlock".into(),
                    excerpt: excerpt_of(orig),
                });
            }
        }

        // KP34 (C++ path): warn against unverified direct FP8 MMA builtins on MACA/xcore1500.
        let re_maca_fp8_mma = static_re!(
            r"(?i)\b(?:__builtin_mxc_mma_[A-Za-z0-9_]*(?:fp8|f8|e4m3|e5m2)[A-Za-z0-9_]*|mma_16x16[A-Za-z0-9_]*(?:fp8|f8|e4m3|e5m2))\b"
        );
        for (lineno, code_part) in &code_lines {
            if re_maca_fp8_mma.is_match(code_part) {
                let orig = raw_lines
                    .get(lineno.saturating_sub(1))
                    .copied()
                    .unwrap_or(code_part);
                diags.push(LintDiagnostic {
                    rule_id: "KP34".into(),
                    severity: port_sev,
                    line: *lineno,
                    message: "maca-xcore1500-slow-direct-fp8-mma: unverified direct FP8 MMA builtin on MACA; default to Soft-FP8 byte_perm + pk_fma_bf16 + 16x16x16bf16 unless verified by a local Day-0 probe".into(),
                    excerpt: excerpt_of(orig),
                });
            }
        }

        // KP40: CUDA <mma.h> / nvcuda::wmma / __dp4a under explicit MACA target (fails standalone cu-bridge / mxcc).
        let is_explicit_maca_backend = policy.language.eq_ignore_ascii_case("maca")
            || policy.target_backend.as_deref().is_some_and(|b| {
                let bl = b.trim().to_ascii_lowercase();
                bl == "maca"
                    || bl.starts_with("xcore")
                    || bl.starts_with("metax")
                    || bl.starts_with("c500")
                    || bl.starts_with("c550")
                    || bl.starts_with("c600")
                    || bl.starts_with("n260")
            });
        if is_explicit_maca_backend {
            let re_mma_header = static_re!(r#"#\s*include\s*[<"]\s*mma\.h\s*[>"]"#);
            let re_nvcuda_wmma = static_re!(r"\bnvcuda\s*::\s*wmma\b");
            let re_nvidia_dp4a = static_re!(r"\b__dp4a\s*\(");
            for (idx, raw) in raw_lines.iter().enumerate() {
                let before_comment = raw.split("//").next().unwrap_or(raw);
                if re_mma_header.is_match(before_comment) {
                    diags.push(LintDiagnostic {
                        rule_id: "KP40".into(),
                        severity: Severity::Error,
                        line: idx + 1,
                        message: "maca-incompatible-wmma-dp4a: <mma.h> / nvcuda::wmma fails on MACA cu-bridge / mxcc; use Wave64 __builtin_mxc_mma_16x16x16{f16,bf16,i8}(x, y, c) with (Thr=(16,4), Val=4) fragments x=X[lane&15,(lane>>4)*4+0..3], y=Y[lane&15,(lane>>4)*4+0..3] yielding out[v]=sum_k X[(lane>>4)*4+v,k]*Y[lane&15,k]+c[v] — pass (a, b, c) for row-major D[row=(lane>>4)*4+v, col=lane&15]=A*B^T, or (b, a, c) for column-major dst[col*M+row] with row=lane&15, col=(lane>>4)*4+v".into(),
                        excerpt: excerpt_of(raw),
                    });
                }
            }
            for (lineno, code_part) in &code_lines {
                let orig = raw_lines
                    .get(lineno.saturating_sub(1))
                    .copied()
                    .unwrap_or(code_part);
                if re_nvcuda_wmma.is_match(code_part) {
                    diags.push(LintDiagnostic {
                        rule_id: "KP40".into(),
                        severity: Severity::Error,
                        line: *lineno,
                        message: "maca-incompatible-wmma-dp4a: nvcuda::wmma fails on MACA cu-bridge / mxcc; use Wave64 __builtin_mxc_mma_16x16x16{f16,bf16,i8}(x, y, c) with (Thr=(16,4), Val=4) fragments x=X[lane&15,(lane>>4)*4+0..3], y=Y[lane&15,(lane>>4)*4+0..3] yielding out[v]=sum_k X[(lane>>4)*4+v,k]*Y[lane&15,k]+c[v] — pass (a, b, c) for row-major D[row=(lane>>4)*4+v, col=lane&15]=A*B^T, or (b, a, c) for column-major dst[col*M+row] with row=lane&15, col=(lane>>4)*4+v".into(),
                        excerpt: excerpt_of(orig),
                    });
                }
                if re_nvidia_dp4a.is_match(code_part) {
                    diags.push(LintDiagnostic {
                        rule_id: "KP40".into(),
                        severity: Severity::Error,
                        line: *lineno,
                        message: "maca-incompatible-wmma-dp4a: CUDA __dp4a() is unavailable under standalone MACA cu-bridge; use __mckl_sdot4 or unpacked int8 4-way dot product with __builtin_mxc_byte_perm".into(),
                        excerpt: excerpt_of(orig),
                    });
                }
            }
        }
    }
    if is_maca_target && is_python_dsl {
        // Re-strip using Python comment rules (#) so comments in TileLang/Triton never false-positive
        // even when policy.language == "maca".
        let py_code_lines = if is_cuda_cpp {
            strip_comments_and_strings(source)
        } else {
            code_lines.clone()
        };
        let has_t_gemm = py_code_lines.iter().any(|(_, c)| c.contains("T.gemm("));
        if has_t_gemm {
            let re_frag_decl =
                static_re!(r#"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*T\.alloc_fragment\s*\("#);
            let re_gemm_call = static_re!(r"T\.gemm\s*\([^,]+,[^,]+,\s*([A-Za-z_][A-Za-z0-9_]*)");
            let re_accum_fp16 = static_re!(r#"accum_dtype\s*=\s*["']float16["']"#);
            let mut gemm_acc_vars: BTreeSet<String> = BTreeSet::new();
            for (_, c) in &py_code_lines {
                for caps in re_gemm_call.captures_iter(c) {
                    gemm_acc_vars.insert(caps[1].to_string());
                }
            }
            for (lineno, code_part) in &py_code_lines {
                let orig_raw = raw_lines
                    .get(lineno.saturating_sub(1))
                    .copied()
                    .unwrap_or(code_part);
                let before_hash = orig_raw.split('#').next().unwrap_or(orig_raw);
                if re_accum_fp16.is_match(before_hash) {
                    diags.push(LintDiagnostic {
                        rule_id: "KP24".into(),
                        severity: port_sev,
                        line: *lineno,
                        message: "maca-tilelang-fp16-accum: XCORE MMA hardware requires float32 accumulators; float16 accumulator fails to compile on MACA".into(),
                        excerpt: excerpt_of(orig_raw),
                    });
                    continue;
                }
                if let Some(caps) = re_frag_decl.captures(orig_raw) {
                    let var = &caps[1];
                    if gemm_acc_vars.contains(var) && before_hash.contains("float16") {
                        diags.push(LintDiagnostic {
                            rule_id: "KP24".into(),
                            severity: port_sev,
                            line: *lineno,
                            message: "maca-tilelang-fp16-accum: XCORE MMA hardware requires float32 accumulators; float16 accumulator fails to compile on MACA".into(),
                            excerpt: excerpt_of(orig_raw),
                        });
                    }
                }
            }
        }

        let has_tl_dot = py_code_lines.iter().any(|(_, c)| c.contains("tl.dot("));
        let re_block_m8 = static_re!(r"\bBLOCK_(?:SIZE_)?M\s*(?::\s*tl\.constexpr\s*)?=\s*8\b");
        let re_num_warps = static_re!(r"\bnum_warps\s*=\s*(\d+)\b");
        for (lineno, code_part) in &py_code_lines {
            let orig = raw_lines
                .get(lineno.saturating_sub(1))
                .copied()
                .unwrap_or(code_part);
            if has_tl_dot && re_block_m8.is_match(code_part) {
                diags.push(LintDiagnostic {
                    rule_id: "KP25".into(),
                    severity: port_sev,
                    line: *lineno,
                    message: "maca-triton-dot-m8-or-warps: BLOCK_M=8 with tl.dot triggers ICE on FlagTree metax backend; use BLOCK_M >= 16".into(),
                    excerpt: excerpt_of(orig),
                });
            }
            for caps in re_num_warps.captures_iter(code_part) {
                if let Ok(nw) = caps[1].parse::<u64>() {
                    if nw > 16 {
                        diags.push(LintDiagnostic {
                            rule_id: "KP25".into(),
                            severity: port_sev,
                            line: *lineno,
                            message: format!(
                                "maca-triton-dot-m8-or-warps: num_warps={nw} exceeds Wave64 1024-thread CTA limit (max num_warps=16 on MACA)"
                            ),
                            excerpt: excerpt_of(orig),
                        });
                    }
                }
            }
        }

        // KP32: Wave64 Triton 2D short-row reduction (axis=1 with BLOCK_D/BLOCK_N/BLOCK_K <= 32).
        let re_short_block_const = static_re!(
            r"\b(BLOCK(?:_SIZE)?_(?:D|N|K|HEAD|COLS?|ROW_?LEN|LAST))\s*(?::\s*tl\.constexpr\s*)?=\s*(\d+)\b"
        );
        let re_2d_reduce = static_re!(r"\btl\.(?:sum|max|min)\s*\([^)]*\baxis\s*=\s*(?:1|-1)\b");
        let mut short_row_dims: Vec<(String, u64)> = Vec::new();
        for (_, code_part) in &py_code_lines {
            for caps in re_short_block_const.captures_iter(code_part) {
                if let Ok(v) = caps[2].parse::<u64>() {
                    if v > 0 && v < 64 {
                        short_row_dims.push((caps[1].to_string(), v));
                    }
                }
            }
        }
        if !short_row_dims.is_empty() {
            for (lineno, code_part) in &py_code_lines {
                if re_2d_reduce.is_match(code_part) {
                    let orig = raw_lines
                        .get(lineno.saturating_sub(1))
                        .copied()
                        .unwrap_or(code_part);
                    let desc = short_row_dims
                        .iter()
                        .map(|(k, v)| format!("{k}={v}"))
                        .collect::<Vec<_>>()
                        .join(",");
                    diags.push(LintDiagnostic {
                        rule_id: "KP32".into(),
                        severity: port_sev,
                        line: *lineno,
                        message: format!(
                            "maca-wave64-short-row-reduction: 2D tl.sum/max/min(axis=1) paired with <64 inner block ({desc}) wraps one Wave64 wavefront across multiple rows; use BLOCK>=64, 1D row layout, or native C++ warp shuffle"
                        ),
                        excerpt: excerpt_of(orig),
                    });
                }
            }
        }

        // KP34 (Python DSL path): direct FP8 MMA in TileLang or Triton without unpack/probe.
        let re_py_fp8_mma = static_re!(
            r"(?i)\b(?:T\.mma[A-Za-z0-9_]*fp8|tl\.dot\s*\([^)]*(?:e4m3|e5m2|float8e4|float8e5))"
        );
        let has_fp8_cast_or_unpack = py_code_lines.iter().any(|(_, c)| {
            let l = c.to_ascii_lowercase();
            l.contains("to(tl.bfloat16)") || l.contains("to(tl.float16)") || l.contains("byte_perm")
        });
        for (lineno, code_part) in &py_code_lines {
            if re_py_fp8_mma.is_match(code_part) && !has_fp8_cast_or_unpack {
                let orig = raw_lines
                    .get(lineno.saturating_sub(1))
                    .copied()
                    .unwrap_or(code_part);
                diags.push(LintDiagnostic {
                    rule_id: "KP34".into(),
                    severity: port_sev,
                    line: *lineno,
                    message: "maca-xcore1500-slow-direct-fp8-mma: direct FP8 MMA/tl.dot without BF16/FP16 unpack risks compile failure or slow software fallback on MACA; unpack to BF16/FP16 or verify with local Day-0 probe".into(),
                    excerpt: excerpt_of(orig),
                });
            }
        }
    }

    // KP33: Triton Split-KV Stage-2 empty-split unmasked mid_out load (uninit NaN/Inf * 0.0 = NaN).
    if is_triton {
        let re_mid_load = static_re!(
            r"\btl\.load\s*\(\s*[A-Za-z0-9_]*(?:mid_out|partial_out|acc_out|stage1_out)[A-Za-z0-9_]*"
        );
        let has_lse_combine = code_lines.iter().any(|(_, c)| {
            let l = c.to_ascii_lowercase();
            l.contains("lse")
        }) && code_lines.iter().any(|(_, c)| c.contains("tl.exp"));
        if has_lse_combine {
            for (idx, (lineno, code_part)) in code_lines.iter().enumerate() {
                if !re_mid_load.is_match(code_part) {
                    continue;
                }
                let end = (idx + 4).min(code_lines.len());
                let call_ctx = code_lines[idx..end]
                    .iter()
                    .map(|(_, s)| s.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                let ctx_low = call_ctx.to_ascii_lowercase();
                let has_lse_mask = ctx_low.contains("mask=")
                    && (ctx_low.contains("lse")
                        || ctx_low.contains("valid")
                        || ctx_low.contains("inf"));
                if !has_lse_mask {
                    let orig = raw_lines
                        .get(lineno.saturating_sub(1))
                        .copied()
                        .unwrap_or(code_part);
                    diags.push(LintDiagnostic {
                        rule_id: "KP33".into(),
                        severity: Severity::Warning,
                        line: *lineno,
                        message: "splitkv-empty-split-unmasked-load: Split-KV Stage-2 loads mid_out/partial_out without masking by (lse > -inf); uninitialized VRAM NaN/Inf * 0.0 poisons output with NaN".into(),
                        excerpt: excerpt_of(orig),
                    });
                }
            }
        }
    }

    // KP26: MACA WSM swizzle_bytes > 256 (512/1024 risks shared-memory overflow or instability).
    if is_maca_target {
        let scan_lines = if is_python_dsl && is_cuda_cpp {
            strip_comments_and_strings(source)
        } else {
            code_lines.clone()
        };
        let re_swizzle_bytes = static_re!(r"(?i)\bswizzle_bytes\s*(?::\s*[^=\n]+)?=\s*(\d+)\b");
        for (lineno, code_part) in &scan_lines {
            let orig = raw_lines
                .get(lineno.saturating_sub(1))
                .copied()
                .unwrap_or(code_part);
            let no_py_comment = code_part.split('#').next().unwrap_or(code_part);
            for caps in re_swizzle_bytes.captures_iter(no_py_comment) {
                if let Ok(val) = caps[1].parse::<u64>() {
                    if val > 256 {
                        diags.push(LintDiagnostic {
                            rule_id: "KP26".into(),
                            severity: port_sev,
                            line: *lineno,
                            message: format!(
                                "maca-wsm-swizzle-overflow: swizzle_bytes={val} exceeds safe MACA WSM swizzle set {{64, 128, 256}} and risks shared-memory overflow or instability; restrict swizzle_bytes <= 256"
                            ),
                            excerpt: excerpt_of(orig),
                        });
                    }
                }
            }
        }
    }

    // KP27: Triton/Gluon int32 program_id/index multiplied by stride (TensorLean int32 overflow class).
    if is_triton {
        let re_jit = static_re!(r"^\s*@(?:triton|gluon)\.jit\b");
        let re_def = static_re!(r"^(\s*)def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(");
        let re_param_i64 = static_re!(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*:\s*tl\.int64\b");
        let re_assign = static_re!(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$");
        let re_i64_cast = static_re!(r"(?i)\.to\s*\(\s*tl\.int64\s*\)|tl\.full\s*\([^)]*tl\.int64");
        let re_idx_src = static_re!(r"\btl\.(?:program_id|arange)\s*\(|\.to\s*\(\s*tl\.int32\s*\)");
        let re_loaded_idx_name = static_re!(r"(?i)(?:idx|slot|page|block|row|tok|loc|off)");
        let re_ident = static_re!(r"\b([A-Za-z_][A-Za-z0-9_]*)\b");
        let re_stride_name = static_re!(r"(?i)^[A-Za-z_][A-Za-z0-9_]*$");
        let is_stride_ident = |s: &str| -> bool {
            re_stride_name.is_match(s) && s.to_ascii_lowercase().contains("stride")
        };
        let re_mul = static_re!(
            r"(?P<lhs>tl\.program_id\s*\([^)]*\)|[A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]*\])?(?P<lcast>\s*\.to\s*\(\s*tl\.int64\s*\))?\s*\*\s*(?P<rhs>tl\.program_id\s*\([^)]*\)|[A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]*\])?(?P<rcast>\s*\.to\s*\(\s*tl\.int64\s*\))?"
        );

        let mut i = 0usize;
        while i < code_lines.len() {
            if !re_jit.is_match(&code_lines[i].1) {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < code_lines.len() && code_lines[j].1.trim().is_empty() {
                j += 1;
            }
            while j < code_lines.len() && code_lines[j].1.trim_start().starts_with('@') {
                j += 1;
            }
            if j >= code_lines.len() {
                break;
            }
            let Some(def_caps) = re_def.captures(&code_lines[j].1) else {
                i = j + 1;
                continue;
            };
            let def_indent = def_caps[1].len();
            let mut sig_buf = String::new();
            let mut k = j;
            while k < code_lines.len() {
                sig_buf.push_str(&code_lines[k].1);
                sig_buf.push('\n');
                if code_lines[k].1.contains("):") || code_lines[k].1.trim_end().ends_with(':') {
                    k += 1;
                    break;
                }
                k += 1;
            }
            let mut int64_vars: BTreeSet<String> = BTreeSet::new();
            for caps in re_param_i64.captures_iter(&sig_buf) {
                int64_vars.insert(caps[1].to_string());
            }
            let mut int32_idx_vars: BTreeSet<String> = BTreeSet::new();
            let mut warned_lines: usize = 0;
            while k < code_lines.len() {
                let (ln, c) = &code_lines[k];
                let trimmed = c.trim();
                if !trimmed.is_empty() {
                    let indent = c.len() - c.trim_start().len();
                    if indent <= def_indent {
                        break;
                    }
                    // Single-pass sequential check: inspect multiplications BEFORE applying
                    // any reassignment on this line so a later `.to(tl.int64)` cannot mask
                    // an earlier int32 `pid * stride` multiplication.
                    if warned_lines < 32 && c.contains('*') {
                        for mc in re_mul.captures_iter(c) {
                            let lhs = &mc["lhs"];
                            let rhs = &mc["rhs"];
                            let has_inline_i64 = mc.name("lcast").is_some()
                                || mc.name("rcast").is_some()
                                || lhs.contains("tl.int64")
                                || rhs.contains("tl.int64");
                            if has_inline_i64 {
                                continue;
                            }
                            let lhs_idx = (lhs.starts_with("tl.program_id")
                                || int32_idx_vars.contains(lhs))
                                && !int64_vars.contains(lhs);
                            let rhs_idx = (rhs.starts_with("tl.program_id")
                                || int32_idx_vars.contains(rhs))
                                && !int64_vars.contains(rhs);
                            let lhs_stride = is_stride_ident(lhs) && !int64_vars.contains(lhs);
                            let rhs_stride = is_stride_ident(rhs) && !int64_vars.contains(rhs);
                            if (lhs_idx && rhs_stride) || (rhs_idx && lhs_stride) {
                                let orig =
                                    raw_lines.get(ln.saturating_sub(1)).copied().unwrap_or(c);
                                diags.push(LintDiagnostic {
                                    rule_id: "KP27".into(),
                                    severity: Severity::Warning,
                                    line: *ln,
                                    message: "triton-int32-stride-overflow: 32-bit program_id/index multiplied by stride wraps past 2^31 elements; cast index or stride with .to(tl.int64)".into(),
                                    excerpt: excerpt_of(orig),
                                });
                                warned_lines += 1;
                                break;
                            }
                        }
                    }
                    if let Some(ac) = re_assign.captures(c) {
                        let lhs = ac[1].to_string();
                        let rhs = &ac[2];
                        if re_i64_cast.is_match(rhs) {
                            int64_vars.insert(lhs.clone());
                            int32_idx_vars.remove(&lhs);
                        } else if !rhs.contains("tl.int64")
                            && !rhs.contains("int64")
                            && (re_idx_src.is_match(rhs)
                                || (rhs.contains("tl.load") && re_loaded_idx_name.is_match(&lhs))
                                || (re_ident
                                    .find_iter(rhs)
                                    .any(|m| int32_idx_vars.contains(m.as_str()))
                                    && !is_stride_ident(&lhs)
                                    && (rhs.contains("//")
                                        || rhs.contains('%')
                                        || rhs.contains('+')
                                        || rhs.contains('-')
                                        || rhs.contains('*')
                                        || rhs.trim() == lhs
                                        || rhs.split_whitespace().count() == 1)))
                        {
                            int32_idx_vars.insert(lhs);
                        }
                    }
                }
                k += 1;
            }
            i = k;
        }
    }

    // KP39: Python host-side device sync anti-patterns that break CUDA/HIP/MACA Graph Capture
    // in production serving engines (vLLM/SGLang). Runs outside @triton.jit device bodies.
    // `.cpu()` inside explicit `device.type == 'cpu'` fallback branches is exempted; sync calls
    // inside `assert` statements downgrade to Warning so legacy assertion-only candidates still
    // pass T0 while runtime `--check-graph-capture` remains the hard execution gate.
    if !is_cuda_cpp && (is_triton || is_python_kernel) {
        let re_py_jit = static_re!(r"^\s*@triton\.jit\b");
        let re_py_def = static_re!(r"^(\s*)def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(");
        let re_sync_call = static_re!(
            r"(?:\.(?:item|tolist|numpy|nonzero|synchronize)\s*\(|\btorch\.(?:nonzero|cuda\.synchronize)\s*\()"
        );
        let re_cpu_call = static_re!(r"\.cpu\s*\(");
        let re_bool_host_if = static_re!(
            r"^\s*(?:el)?if\b[^#\n]*(?:\.(?:any|all)\s*\(|\btorch\.(?:any|all)\s*\(|\bbool\s*\([^#\n]*\.(?:item|any|all)\s*\()"
        );
        let re_cpu_guard = static_re!(
            r#"^\s*(?:el)?if\b[^:]*(?:\.type\s*==\s*["']cpu["']|\bis_cpu\b|not\s+[A-Za-z0-9_.]+\.is_cuda\b)"#
        );
        let re_assert_start = static_re!(r"^\s*assert\b");

        let mut pending_jit = false;
        let mut waiting_jit_sig = false;
        let mut jit_def_indent: Option<usize> = None;
        let mut cpu_guard_indent: Option<usize> = None;
        let mut assert_paren_depth: isize = 0;
        let mut in_assert_cont = false;

        for (lineno, code_part) in &code_lines {
            let orig = raw_lines
                .get(lineno.saturating_sub(1))
                .copied()
                .unwrap_or(code_part);
            let orig_no_comment = orig.split('#').next().unwrap_or(orig);
            let trimmed = code_part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let indent = code_part.len() - code_part.trim_start().len();

            if let Some(gi) = cpu_guard_indent {
                if indent <= gi {
                    cpu_guard_indent = None;
                }
            }

            if waiting_jit_sig {
                if code_part.trim_end().ends_with(':') {
                    waiting_jit_sig = false;
                }
                continue;
            }
            if let Some(di) = jit_def_indent {
                if indent <= di
                    && !trimmed.starts_with(')')
                    && !trimmed.starts_with(']')
                    && !trimmed.starts_with('}')
                {
                    jit_def_indent = None;
                } else {
                    continue;
                }
            }
            if re_py_jit.is_match(code_part) {
                pending_jit = true;
                continue;
            }
            if pending_jit {
                if trimmed.starts_with('@') {
                    continue;
                }
                if let Some(dc) = re_py_def.captures(code_part) {
                    jit_def_indent = Some(dc[1].len());
                    waiting_jit_sig = !code_part.trim_end().ends_with(':');
                    pending_jit = false;
                    continue;
                }
                pending_jit = false;
            }

            if re_cpu_guard.is_match(orig_no_comment) {
                cpu_guard_indent = Some(indent);
            }

            let is_assert_line =
                in_assert_cont || assert_paren_depth > 0 || re_assert_start.is_match(code_part);
            let t_end = code_part.trim_end();
            let has_bs = t_end.ends_with('\\');
            if is_assert_line {
                let opens = code_part
                    .chars()
                    .filter(|&ch| ch == '(' || ch == '[' || ch == '{')
                    .count() as isize;
                let closes = code_part
                    .chars()
                    .filter(|&ch| ch == ')' || ch == ']' || ch == '}')
                    .count() as isize;
                assert_paren_depth = (assert_paren_depth + opens - closes).max(0);
                in_assert_cont = has_bs;
            }

            let mut emitted_kp39 = false;
            if let Some(m) = re_sync_call.find(code_part) {
                let tok = m.as_str().trim_end_matches('(').trim();
                let (sev, msg) = if is_assert_line {
                    (
                        Severity::Warning,
                        format!(
                            "graph-capture-assert-sync: '{tok}()' inside assert triggers device-to-host sync and fails CUDA/HIP/MACA Graph Capture"
                        ),
                    )
                } else {
                    (
                        Severity::Error,
                        format!(
                            "graph-capture-host-sync: '{tok}()' triggers device-to-host sync and breaks CUDA/HIP/MACA Graph Capture in vLLM/SGLang"
                        ),
                    )
                };
                diags.push(LintDiagnostic {
                    rule_id: "KP39".into(),
                    severity: sev,
                    line: *lineno,
                    message: msg,
                    excerpt: excerpt_of(orig),
                });
                emitted_kp39 = true;
            }
            if !emitted_kp39 && cpu_guard_indent.is_none() && re_cpu_call.is_match(code_part) {
                let (sev, msg) = if is_assert_line {
                    (
                        Severity::Warning,
                        "graph-capture-assert-sync: '.cpu()' inside assert triggers device-to-host sync and fails CUDA/HIP/MACA Graph Capture".into(),
                    )
                } else {
                    (
                        Severity::Error,
                        "graph-capture-host-sync: '.cpu()' triggers device-to-host sync and breaks CUDA/HIP/MACA Graph Capture in vLLM/SGLang".into(),
                    )
                };
                diags.push(LintDiagnostic {
                    rule_id: "KP39".into(),
                    severity: sev,
                    line: *lineno,
                    message: msg,
                    excerpt: excerpt_of(orig),
                });
                emitted_kp39 = true;
            }
            if !emitted_kp39 && !is_assert_line && re_bool_host_if.is_match(code_part) {
                diags.push(LintDiagnostic {
                    rule_id: "KP39".into(),
                    severity: Severity::Error,
                    line: *lineno,
                    message: "graph-capture-host-sync: host conditional on tensor reduction (.any/.all/.item) triggers device-to-host sync and breaks CUDA/HIP/MACA Graph Capture".into(),
                    excerpt: excerpt_of(orig),
                });
            }
        }
    }

    // KP28: SM90/SM100 async primitive sync hazards (TensorLean FA4 / DeepGEMM / TileLang classes).
    // Note: PTX instructions often appear inside inline asm string literals, so strip only comments
    // (/* ... */ block comments, // and # line comments, preserving string contents and line numbers).
    let kp28_source = if is_cuda_cpp {
        let mut out = String::with_capacity(source.len());
        let bytes = source.as_bytes();
        let mut bi = 0usize;
        let mut in_block_comment = false;
        let mut in_str = false;
        let mut escape = false;
        while bi < bytes.len() {
            let b = bytes[bi];
            if in_block_comment {
                if b == b'*' && bi + 1 < bytes.len() && bytes[bi + 1] == b'/' {
                    out.push(' ');
                    out.push(' ');
                    bi += 2;
                    in_block_comment = false;
                } else if b == b'\n' {
                    out.push('\n');
                    bi += 1;
                } else {
                    out.push(' ');
                    bi += 1;
                }
            } else if in_str {
                out.push(b as char);
                if escape {
                    escape = false;
                } else if b == b'\\' {
                    escape = true;
                } else if b == b'"' {
                    in_str = false;
                }
                bi += 1;
            } else if b == b'/' && bi + 1 < bytes.len() && bytes[bi + 1] == b'*' {
                out.push(' ');
                out.push(' ');
                bi += 2;
                in_block_comment = true;
            } else if b == b'"' {
                in_str = true;
                out.push('"');
                bi += 1;
            } else {
                out.push(b as char);
                bi += 1;
            }
        }
        out
    } else {
        source.to_string()
    };
    let kp28_lines: Vec<(usize, String)> = kp28_source
        .lines()
        .enumerate()
        .map(|(idx, line)| {
            let trimmed = if is_cuda_cpp {
                line.split("//").next().unwrap_or(line)
            } else {
                line.split('#').next().unwrap_or(line)
            };
            (idx + 1, trimmed.to_string())
        })
        .collect();
    let kp28_full = kp28_lines
        .iter()
        .map(|(_, s)| s.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    if is_cuda_cpp
        || is_tilelang
        || kp28_full.contains("tcgen05")
        || kp28_full.contains("mbarrier")
        || kp28_full.contains("st.bulk")
        || kp28_full.contains("cp.async.bulk")
        || kp28_full.contains("shared::cluster")
        || kp28_full.contains("barrier.cluster")
    {
        let re_tcgen05_op = static_re!(
            r"\btcgen05(?:[._](?:mma|ld|st|cp|alloc|dealloc)|_(?:mma|ld|st|cp|alloc|dealloc)[A-Za-z0-9_]*)\b"
        );
        let re_tcgen05_sync = static_re!(
            r"\btcgen05(?:[._](?:wait|commit|fence)|_(?:after|before)_thread_sync)\b|\b(?:mbarrier[._](?:try_wait|test_wait|wait)|wait_group|arrive_and_wait)\b"
        );
        let has_tcgen05_sync = kp28_lines.iter().any(|(_, c)| re_tcgen05_sync.is_match(c));
        if !has_tcgen05_sync {
            if let Some((ln, c)) = kp28_lines.iter().find(|(_, c)| re_tcgen05_op.is_match(c)) {
                let orig = raw_lines.get(ln.saturating_sub(1)).copied().unwrap_or(c);
                diags.push(LintDiagnostic {
                    rule_id: "KP28".into(),
                    severity: Severity::Error,
                    line: *ln,
                    message: "async-tcgen05-unpaired-wait: tcgen05 async MMA/TMEM operation detected with no tcgen05.wait/commit or barrier wait in file".into(),
                    excerpt: excerpt_of(orig),
                });
            }
        }

        let re_bulk_op = static_re!(r"\b(?:cp\.async\.bulk|st\.bulk)\b");
        let re_bulk_sync = static_re!(
            r"\b(?:mbarrier[._](?:try_wait|test_wait|wait|arrive|complete_tx)|fence\.proxy\.async|cp\.async\.bulk\.wait_group|bar\.sync|__syncthreads|arrive_and_wait|wait_group)\b"
        );
        let has_bulk_sync = kp28_lines.iter().any(|(_, c)| re_bulk_sync.is_match(c));
        if !has_bulk_sync {
            if let Some((ln, c)) = kp28_lines.iter().find(|(_, c)| re_bulk_op.is_match(c)) {
                let orig = raw_lines.get(ln.saturating_sub(1)).copied().unwrap_or(c);
                diags.push(LintDiagnostic {
                    rule_id: "KP28".into(),
                    severity: Severity::Error,
                    line: *ln,
                    message: "async-bulk-unpaired-sync: cp.async.bulk/st.bulk detected with no mbarrier/fence.proxy.async/wait_group/block sync in file".into(),
                    excerpt: excerpt_of(orig),
                });
            }
        }

        let re_mbar_init = static_re!(r"\bmbarrier(?:\.init|_init)\b");
        let re_elect_guard = static_re!(
            r"\belect_one[A-Za-z0-9_]*\b|\b(?:threadIdx\.x|tid|lane|lane_id|laneid)\s*==\s*0\b|%\s*32\s*==\s*0\b"
        );
        let has_elect_guard = kp28_lines.iter().any(|(_, c)| re_elect_guard.is_match(c));
        if !has_elect_guard {
            if let Some((ln, c)) = kp28_lines.iter().find(|(_, c)| re_mbar_init.is_match(c)) {
                let orig = raw_lines.get(ln.saturating_sub(1)).copied().unwrap_or(c);
                diags.push(LintDiagnostic {
                    rule_id: "KP28".into(),
                    severity: Severity::Warning,
                    line: *ln,
                    message: "mbarrier-init-without-elect: mbarrier initialization detected without elect_one or thread/lane-0 leader guard (PTX UB if executed by all lanes)".into(),
                    excerpt: excerpt_of(orig),
                });
            }
        }

        // Inter-SM DSM ordering hazards (arXiv:2612.37482):
        // 1) Narrow CTA async proxy fence orders only the issuing CTA's own SMEM and fails when
        //    paired with remote shared::cluster accesses and a relaxed cluster barrier.
        let re_narrow_cta_fence = static_re!(
            r"\b(?:fence\.proxy\.async\.shared::cta|FENCE\.VIEW\.ASYNC\.S|MEMBAR\.ALL\.CTA)\b"
        );
        let re_remote_dsm = static_re!(
            r"\b(?:mapa(?:\.shared)?::cluster|map_shared_rank)\b|\b(?:st|ld|cp\.async\.bulk)[^\n;]*shared::cluster\b"
        );
        let re_relaxed_cluster_arrive =
            static_re!(r"\b(?:barrier\.cluster\.arrive\.relaxed|cluster_arrive_relaxed)\b");
        let re_cluster_sync_or_async_push = static_re!(
            r"\b(?:cluster\.sync|this_cluster\s*\(\s*\)\s*\.sync|cluster_sync|st\.async|red\.async)\b"
        );
        let re_cluster_arrive_any = static_re!(r"\bbarrier\.cluster\.arrive(?:\.[A-Za-z0-9_]+)*\b");
        let re_cluster_wait = static_re!(r"\b(?:barrier\.cluster\.wait|cluster_wait)\b");

        let has_narrow_cta_fence = kp28_lines
            .iter()
            .any(|(_, c)| re_narrow_cta_fence.is_match(c));
        let has_remote_dsm = kp28_lines.iter().any(|(_, c)| re_remote_dsm.is_match(c));
        let relaxed_line = kp28_lines
            .iter()
            .find(|(_, c)| re_relaxed_cluster_arrive.is_match(c));
        let has_non_relaxed_cluster_arrive = kp28_lines.iter().any(|(_, c)| {
            re_cluster_arrive_any
                .find_iter(c)
                .any(|m| !m.as_str().contains(".relaxed"))
        });
        let has_cluster_wait = kp28_lines.iter().any(|(_, c)| re_cluster_wait.is_match(c));
        let has_safe_cluster_release = kp28_lines
            .iter()
            .any(|(_, c)| re_cluster_sync_or_async_push.is_match(c))
            || has_non_relaxed_cluster_arrive;

        if has_narrow_cta_fence && has_remote_dsm && !has_safe_cluster_release {
            if let Some((ln, c)) = relaxed_line {
                let orig = raw_lines.get(ln.saturating_sub(1)).copied().unwrap_or(c);
                diags.push(LintDiagnostic {
                    rule_id: "KP28".into(),
                    severity: Severity::Error,
                    line: *ln,
                    message: "narrow-fence-remote-dsm-hazard: narrow CTA fence (fence.proxy.async.shared::cta / FENCE.VIEW.ASYNC.S) orders only local CTA shared memory and fails on remote shared::cluster accesses before a relaxed cluster barrier; use cluster.sync(), release arrive, or st.async + receiver mbarrier".into(),
                    excerpt: excerpt_of(orig),
                });
            }
        }

        // 2) Outgoing cp.async.bulk into remote shared::cluster signals ONLY the receiver's mbarrier;
        //    without full cluster release+wait synchronization, reusing the local source buffer triggers
        //    WAR overwrite corruption on >=4-16 KB tiles.
        let re_cluster_bulk_copy = static_re!(r"\bcp\.async\.bulk[^\n;]*shared::cluster\b");
        let has_full_cluster_barrier = kp28_lines.iter().any(|(_, c)| {
            c.contains("cluster.sync")
                || c.contains(".sync()") && c.contains("this_cluster")
                || c.contains("cluster_sync")
        }) || (has_non_relaxed_cluster_arrive && has_cluster_wait);
        if !has_full_cluster_barrier {
            if let Some((ln, c)) = kp28_lines
                .iter()
                .find(|(_, c)| re_cluster_bulk_copy.is_match(c))
            {
                let orig = raw_lines.get(ln.saturating_sub(1)).copied().unwrap_or(c);
                diags.push(LintDiagnostic {
                    rule_id: "KP28".into(),
                    severity: Severity::Warning,
                    line: *ln,
                    message: "cp-async-bulk-cluster-source-war: cp.async.bulk into remote shared::cluster reports completion only to the receiver's mbarrier; guard local source-buffer reuse with cluster.sync() or separate double-buffered passes to avoid >=4 KB WAR overwrite races".into(),
                    excerpt: excerpt_of(orig),
                });
            }
        }
    }

    if is_triton {
        diags.extend(triton_deductive_contract_diags(&code_lines, &raw_lines));
    }

    // KP41-KP52: Pure-Rust joint host-to-kernel symbolic AD/corner-sieve, 4-domain abstract
    // interpretation & cross-vendor protocol verifier.
    let kp27_lines: BTreeSet<usize> = diags
        .iter()
        .filter(|d| d.rule_id == "KP27")
        .map(|d| d.line)
        .collect();
    for sym_d in super::symbolic::verify_kernel_symbolic_diags(
        source,
        &code_lines,
        &raw_lines,
        is_cuda_cpp,
        is_triton,
        policy,
        None,
    ) {
        if sym_d.rule_id == "KP50" && kp27_lines.contains(&sym_d.line) {
            continue;
        }
        diags.push(sym_d);
    }

    // KP35 + recursive embedded C++/CUDA/HIP/MACA lint when allow_native_cpp_extension is opted in.
    if policy.allow_native_cpp_extension && !is_cuda_cpp {
        diags.extend(audit_embedded_native_cpp(source, &raw_lines, policy));
    }

    build_report("kernel", diags)
}

#[cfg(test)]
mod inter_sm_kp28_tests {
    use super::*;

    #[test]
    fn kp28_flags_narrow_cta_fence_with_remote_dsm_and_relaxed_cluster_barrier() {
        let pol = PreflightPolicy {
            language: "cuda".into(),
            ..Default::default()
        };

        let broken_remote_dsm = r#"
__global__ void __cluster_dims__(4, 1, 1) bad_dsm_reduce(float* out) {
    __shared__ float buf[1024];
    asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(peer_addr), "f"(1.0f));
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;");
    asm volatile("barrier.cluster.wait.aligned;");
    out[threadIdx.x] = buf[threadIdx.x];
}
"#;
        let rep = lint_kernel_source(broken_remote_dsm, &pol);
        assert!(
            !rep.passed
                && rep
                    .diagnostics
                    .iter()
                    .any(|d| d.rule_id == "KP28"
                        && d.message.contains("narrow-fence-remote-dsm-hazard")),
            "expected KP28 narrow-fence-remote-dsm-hazard Error, got {:?}",
            rep.diagnostics
        );

        // Local-CTA-only SMEM write + narrow CTA fence + relaxed cluster barrier is valid.
        let valid_local_smem = r#"
__global__ void __cluster_dims__(4, 1, 1) ok_local_smem(float* out) {
    __shared__ float buf[1024];
    buf[threadIdx.x] = 1.0f;
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;");
    asm volatile("barrier.cluster.wait.aligned;");
    out[threadIdx.x] = buf[threadIdx.x];
}
"#;
        let ok_rep = lint_kernel_source(valid_local_smem, &pol);
        assert!(
            !ok_rep.diagnostics.iter().any(
                |d| d.rule_id == "KP28" && d.message.contains("narrow-fence-remote-dsm-hazard")
            ),
            "local-CTA narrow fence must not trigger remote-DSM error: {:?}",
            ok_rep.diagnostics
        );
    }

    #[test]
    fn kp28_warns_on_remote_cluster_bulk_copy_without_full_cluster_release_barrier() {
        let pol = PreflightPolicy {
            language: "cuda".into(),
            ..Default::default()
        };

        let war_hazard = r#"
__global__ void __cluster_dims__(4, 1, 1) cluster_bulk_war(uint64_t* mbar) {
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mbar_addr));
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], 16384, [%2];"
            :: "r"(dst_dsm), "r"(src_smem), "r"(peer_mbar));
    }
    asm volatile("mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;" :: "r"(mbar_addr));
}
"#;
        let rep = lint_kernel_source(war_hazard, &pol);
        assert!(
            rep.diagnostics
                .iter()
                .any(|d| d.rule_id == "KP28"
                    && d.message.contains("cp-async-bulk-cluster-source-war")),
            "expected KP28 cp-async-bulk-cluster-source-war Warning, got {:?}",
            rep.diagnostics
        );

        let guarded =
            format!("{war_hazard}\n// full sync:\n__device__ void f() {{ cluster.sync(); }}\n");
        let ok_rep = lint_kernel_source(&guarded, &pol);
        assert!(
            !ok_rep
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP28"
                    && d.message.contains("cp-async-bulk-cluster-source-war")),
            "cluster.sync() must clear cp-async-bulk-cluster-source-war: {:?}",
            ok_rep.diagnostics
        );
    }
}

#[cfg(test)]
mod c600_native_cpp_tests {
    use super::*;

    #[test]
    fn kp32_kp33_kp34_fire_and_clear() {
        let maca_pol = PreflightPolicy {
            language: "maca".into(),
            target_warp_size: Some(64),
            target_backend: Some("maca".into()),
            ..Default::default()
        };

        // KP32: Wave64 short-row 2D reduction
        let bad_red = r#"
import triton
import triton.language as tl
@triton.jit
def short_row_k(x_ptr, y_ptr, BLOCK_D: tl.constexpr = 32):
    offs = tl.arange(0, 32)
    x = tl.load(x_ptr + offs)
    s = tl.sum(x, axis=1)
    tl.store(y_ptr, s)
def launch(x, y):
    short_row_k[(1,)](x, y)
"#;
        let r32 = lint_kernel_source(bad_red, &maca_pol);
        assert!(
            r32.diagnostics.iter().any(|d| d.rule_id == "KP32"),
            "{:?}",
            r32.diagnostics
        );

        // KP33: Split-KV Stage-2 unmasked mid_out load
        let bad_split = r#"
import triton
import triton.language as tl
@triton.jit
def stage2_k(mid_out_ptr, lse_ptr, out_ptr):
    lse = tl.load(lse_ptr)
    w = tl.exp2(lse)
    v = tl.load(mid_out_ptr)
    tl.store(out_ptr, v * w)
def launch(m, l, o):
    stage2_k[(1,)](m, l, o)
"#;
        let r33 = lint_kernel_source(bad_split, &PreflightPolicy::default());
        assert!(
            r33.diagnostics.iter().any(|d| d.rule_id == "KP33"),
            "{:?}",
            r33.diagnostics
        );

        let good_split = bad_split.replace(
            "v = tl.load(mid_out_ptr)",
            "v = tl.load(mid_out_ptr, mask=(lse > float('-inf')), other=0.0)",
        );
        let r33_ok = lint_kernel_source(&good_split, &PreflightPolicy::default());
        assert!(
            !r33_ok.diagnostics.iter().any(|d| d.rule_id == "KP33"),
            "{:?}",
            r33_ok.diagnostics
        );

        // KP34: unverified direct FP8 MMA builtin on MACA
        let bad_fp8 = r#"
__global__ void fp8_k() {
    auto c = __builtin_mxc_mma_16x16x32fp8(a, b, acc);
}
"#;
        let r34 = lint_kernel_source(bad_fp8, &maca_pol);
        assert!(
            r34.diagnostics.iter().any(|d| d.rule_id == "KP34"),
            "{:?}",
            r34.diagnostics
        );
    }

    #[test]
    fn allow_native_cpp_extension_is_default_off_and_audits_embedded_sources() {
        let py_inline = r#"
from torch.utils.cpp_extension import load_inline
cuda_src = """
__global__ void vec_add(float* y, const float* x) {
    int i = threadIdx.x;
    y[i] = x[i];
}
"""
cpp_src = """
void vec_add_wrap(void* y, const void* x);
"""
mod = load_inline(
    name="vec_add_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    extra_cuda_cflags=["-O3", "-Xptxas=-v"],
)
"#;
        // Default policy MUST reject load_inline (KP08).
        let def_rep = lint_kernel_source(py_inline, &PreflightPolicy::default());
        assert!(
            def_rep.diagnostics.iter().any(|d| d.rule_id == "KP08"),
            "expected KP08 when allow_native_cpp_extension=false: {:?}",
            def_rep.diagnostics
        );

        // Opt-in policy accepts clean embedded CUDA with -Xptxas=-v.
        let mut opt_pol = PreflightPolicy {
            allow_native_cpp_extension: true,
            ..Default::default()
        };
        opt_pol
            .banned_dotted_attrs
            .push("torch.utils.cpp_extension.load_inline".into());
        let ok_rep = lint_kernel_source(py_inline, &opt_pol);
        assert!(
            ok_rep.passed,
            "expected audited inline CUDA to pass, got {:?}",
            ok_rep.diagnostics
        );

        // Unsafe host call inside embedded CUDA + unsafe linker flag MUST be rejected.
        let bad_inline = py_inline
            .replace("y[i] = x[i];", "system(\"ls\"); y[i] = x[i];")
            .replace("\"-Xptxas=-v\"", "\"-Wl,--rpath=/tmp\"");
        let bad_rep = lint_kernel_source(&bad_inline, &opt_pol);
        assert!(!bad_rep.passed);
        assert!(
            bad_rep
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP09" && d.message.contains("embedded cuda_sources")),
            "expected KP09 on embedded cuda_sources: {:?}",
            bad_rep.diagnostics
        );
        assert!(
            bad_rep
                .diagnostics
                .iter()
                .any(|d| d.rule_id == "KP35" && d.severity == Severity::Error),
            "expected KP35 error on unsafe flags: {:?}",
            bad_rep.diagnostics
        );
    }
}
