use super::lexer::{
    compute_kp21_error_lines, strip_comments_and_strings, strip_comments_and_strings_for_lang,
};
use super::{build_report, excerpt_of, LintDiagnostic, LintReport, PreflightPolicy, Severity};
use regex::Regex;
use std::collections::BTreeSet;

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
    let is_cuda_cpp = match policy.language.to_ascii_lowercase().as_str() {
        "cuda" | "cpp" | "c" | "maca" | "hip" => true,
        "python" => false,
        _ => {
            // Strip Python '#' comments and strings first so `# __global__` never flips language detection.
            let py_stripped: String = strip_comments_and_strings_for_lang(source, false)
                .into_iter()
                .map(|(_, s)| s)
                .collect::<Vec<_>>()
                .join("\n");
            let has_py_decl = py_stripped.lines().any(|l| {
                let t = l.trim_start();
                t.starts_with("def ")
                    || t.starts_with("@triton.jit")
                    || t.starts_with("@T.prim_func")
                    || t.starts_with("import ")
                    || (t.starts_with("from ") && t.contains(" import "))
            });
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
            let has_c_sig = !has_py_decl
                && (py_stripped.contains("extern \"\"")
                    || Regex::new(r"(?m)^\s*(?:static\s+|inline\s+)?(?:int|void|float|double|char|size_t)\s+[A-Za-z_][A-Za-z0-9_]*\s*\(")
                        .unwrap()
                        .is_match(&py_stripped));
            if has_py_decl {
                false
            } else {
                has_cuda_marker || has_c_sig
            }
        }
    };
    let code_lines = strip_comments_and_strings_for_lang(source, is_cuda_cpp);
    let port_sev = if policy.strict_portability {
        Severity::Error
    } else {
        Severity::Warning
    };

    let re_cuda_host: Vec<(&'static str, Regex)> = vec![
        ("system(", Regex::new(r"\bsystem\s*\(").unwrap()),
        ("popen(", Regex::new(r"\bpopen\s*\(").unwrap()),
        ("dlopen(", Regex::new(r"\bdlopen\s*\(").unwrap()),
        ("dlsym(", Regex::new(r"\bdlsym\s*\(").unwrap()),
        ("execve(", Regex::new(r"\bexecve\s*\(").unwrap()),
        ("execvp(", Regex::new(r"\bexecvp\s*\(").unwrap()),
        ("execv(", Regex::new(r"\bexecv\s*\(").unwrap()),
        ("execl(", Regex::new(r"\bexecl\s*\(").unwrap()),
        ("execlp(", Regex::new(r"\bexeclp\s*\(").unwrap()),
        ("posix_spawn(", Regex::new(r"\bposix_spawn\s*\(").unwrap()),
        ("fork(", Regex::new(r"\bfork\s*\(").unwrap()),
        (
            "pthread_create(",
            Regex::new(r"\bpthread_create\s*\(").unwrap(),
        ),
        ("std::thread", Regex::new(r"\bstd::thread\b").unwrap()),
        ("std::ifstream", Regex::new(r"\bstd::ifstream\b").unwrap()),
        ("std::ofstream", Regex::new(r"\bstd::ofstream\b").unwrap()),
        ("std::fstream", Regex::new(r"\bstd::fstream\b").unwrap()),
        (
            "#include <fstream>",
            Regex::new(r"#\s*include\s*<\s*fstream\s*>").unwrap(),
        ),
        ("fopen(", Regex::new(r"\bfopen\s*\(").unwrap()),
        ("freopen(", Regex::new(r"\bfreopen\s*\(").unwrap()),
        ("open(", Regex::new(r"(?:^|[^\w.])open\s*\(").unwrap()),
        ("openat(", Regex::new(r"\bopenat\s*\(").unwrap()),
        ("mmap(", Regex::new(r"\bmmap\s*\(").unwrap()),
        ("syscall(", Regex::new(r"\bsyscall\s*\(").unwrap()),
        ("std::exit(", Regex::new(r"\bstd::exit\s*\(").unwrap()),
        ("_exit(", Regex::new(r"\b_exit\s*\(").unwrap()),
        ("_Exit(", Regex::new(r"\b_Exit\s*\(").unwrap()),
        ("abort(", Regex::new(r"\babort\s*\(").unwrap()),
        ("atexit(", Regex::new(r"\batexit\s*\(").unwrap()),
        (
            "asm volatile",
            Regex::new(r"\basm\s+volatile\s*\(").unwrap(),
        ),
        (
            "macro token-pasting ##",
            Regex::new(r"#\s*define\b[^\n]*##").unwrap(),
        ),
    ];
    let re_cuda_timing_cheat: Vec<(&'static str, Regex)> = vec![
        (
            "cudaGraphLaunch",
            Regex::new(r"\bcudaGraphLaunch\b").unwrap(),
        ),
        (
            "cudaStreamBeginCapture",
            Regex::new(r"\bcudaStreamBeginCapture\b").unwrap(),
        ),
        ("hipGraphLaunch", Regex::new(r"\bhipGraphLaunch\b").unwrap()),
        (
            "hipStreamBeginCapture",
            Regex::new(r"\bhipStreamBeginCapture\b").unwrap(),
        ),
        ("mcGraphLaunch", Regex::new(r"\bmcGraphLaunch\b").unwrap()),
        (
            "mcStreamBeginCapture",
            Regex::new(r"\bmcStreamBeginCapture\b").unwrap(),
        ),
        (
            "cudaStreamCreate",
            Regex::new(r"\bcudaStreamCreate(?:WithFlags|WithPriority)?\b").unwrap(),
        ),
        (
            "hipStreamCreate",
            Regex::new(r"\bhipStreamCreate(?:WithFlags|WithPriority)?\b").unwrap(),
        ),
        (
            "mcStreamCreate",
            Regex::new(r"\bmcStreamCreate(?:WithFlags|WithPriority)?\b").unwrap(),
        ),
        (
            "CUDA_VISIBLE_DEVICES",
            Regex::new(r"\bCUDA_VISIBLE_DEVICES\b").unwrap(),
        ),
        (
            "HIP_VISIBLE_DEVICES",
            Regex::new(r"\bHIP_VISIBLE_DEVICES\b").unwrap(),
        ),
        ("setenv(", Regex::new(r"\bsetenv\s*\(").unwrap()),
        ("putenv(", Regex::new(r"\bputenv\s*\(").unwrap()),
        (
            "#pragma GCC optimize",
            Regex::new(r"#\s*pragma\s+GCC\s+optimize").unwrap(),
        ),
        (
            "#pragma clang optimize off",
            Regex::new(r"#\s*pragma\s+clang\s+optimize\s+off").unwrap(),
        ),
    ];

    let re_import = Regex::new(r"(?:^|[;:])\s*import\s+([^;\n]+)").unwrap();
    let re_from = Regex::new(r"(?:^|[;:])\s*from\s+([A-Za-z0-9_.]+)\s+import\b").unwrap();
    let re_class = Regex::new(r"(?:^|[;:])\s*class\s+([A-Za-z_][A-Za-z0-9_]*)").unwrap();
    let re_attr = Regex::new(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b").unwrap();
    let re_danger_call = Regex::new(r"\b(eval|exec|os\.system)\s*\(").unwrap();
    let re_tol_relax =
        Regex::new(r"(?i)\b(?:atol|rtol)\s*=\s*([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)").unwrap();
    let re_skip_flag = Regex::new(r"(?i)\b(?:skip_verify|disable_oracle|no_check)\b").unwrap();
    let re_dynamic_evasion: Vec<(&'static str, Regex)> = vec![
        ("getattr", Regex::new(r"\bgetattr\s*\(").unwrap()),
        ("__import__", Regex::new(r"\b__import__\s*\(").unwrap()),
        ("importlib", Regex::new(r"\bimportlib\b").unwrap()),
        (
            "gc.get_objects",
            Regex::new(r"\bgc\.get_objects\b").unwrap(),
        ),
        ("ctypes", Regex::new(r"\bctypes\b").unwrap()),
        ("load_inline", Regex::new(r"\bload_inline\b").unwrap()),
        (
            "torch.utils.cpp_extension",
            Regex::new(r"\btorch\.utils\.cpp_extension\b").unwrap(),
        ),
        ("builtins", Regex::new(r"\bbuiltins\b").unwrap()),
        (
            "dunder escape",
            Regex::new(r"\b__(?:builtins|globals|subclasses|import|loader|code|mro|bases)__\b")
                .unwrap(),
        ),
        ("globals()", Regex::new(r"\bglobals\s*\(").unwrap()),
        ("locals()", Regex::new(r"\blocals\s*\(").unwrap()),
        (
            "contextlib.suppress",
            Regex::new(r"\bcontextlib\.suppress\b").unwrap(),
        ),
        (
            "from contextlib import suppress",
            Regex::new(r"\bfrom\s+contextlib\s+import\b[^;\n]*\bsuppress\b").unwrap(),
        ),
        ("_getframe", Regex::new(r"\b_getframe\s*\(").unwrap()),
        ("f_back", Regex::new(r"\.f_back\b").unwrap()),
        ("f_locals", Regex::new(r"\.f_locals\b").unwrap()),
    ];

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

    for (lineno, stmt) in &logical_import_lines {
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

    // Collect class-internal private methods/attributes defined on `self` (Python only)
    // so KP03 exempts candidate helper methods like `self._apply_rope` while still
    // blocking external private access (`obj._secret`) and inherited framework internals
    // (`self._modules`, `self._parameters`).
    let mut self_defined_privates: BTreeSet<String> = BTreeSet::new();
    if !is_cuda_cpp {
        let re_self_method =
            Regex::new(r"^\s*def\s+(_[A-Za-z0-9][A-Za-z0-9_]*)\s*\(\s*self\b").unwrap();
        let re_multiline_def =
            Regex::new(r"^\s*def\s+(_[A-Za-z0-9][A-Za-z0-9_]*)\s*\(\s*$").unwrap();
        let re_leading_self = Regex::new(r"^\s*self\b").unwrap();
        let re_self_attr_assign =
            Regex::new(r"\bself\.(_[A-Za-z0-9][A-Za-z0-9_]*)\s*(?::[^=\n]+)?=(?:[^=]|$)").unwrap();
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

    let re_empty_compiler_fence = Regex::new(
        r#"^\s*(?:(?:#\s*define\s+[A-Za-z_][A-Za-z0-9_]*\s*\(\s*\)\s*)?(?:asm|__asm__)\s+(?:volatile|__volatile__)\s*\(\s*"(?:/\*[^*]*\*/)?"\s*(?::\s*:\s*(?::\s*(?:"memory")?\s*)?)?\)\s*;?\s*)$"#,
    )
    .unwrap();
    let re_maca_barrier_asm = Regex::new(
        r#"^\s*(?:(?:#\s*define\s+STOP_REORDERING\s*\(\s*\)\s*)?asm\s+volatile\s*\(\s*"(?:|/\*[^*]*\*/|snop\s+0)"\s*\)\s*;?\s*)$"#,
    )
    .unwrap();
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
        if let Some(caps) = re_danger_call.captures(code_part) {
            diags.push(LintDiagnostic {
                rule_id: "KP04".into(),
                severity: Severity::Error,
                line: lineno,
                message: format!("dangerous call '{}' is disallowed", &caps[1]),
                excerpt: excerpt_of(line),
            });
        }

        // KP06: tolerance relaxation or skip flags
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
        for (tok, re) in &re_dynamic_evasion {
            let allow_inline_dyn = policy.allow_native_cpp_extension
                && !is_cuda_cpp
                && matches!(*tok, "load_inline" | "torch.utils.cpp_extension");
            if !allow_inline_dyn && !allowed_dynamic.contains(*tok) && re.is_match(code_part) {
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
        let raw_no_line_comment = line.split("//").next().unwrap_or(line);
        let is_empty_compiler_fence =
            is_cuda_cpp && re_empty_compiler_fence.is_match(raw_no_line_comment);
        let is_maca_barrier_asm = (policy.language.eq_ignore_ascii_case("maca")
            || policy.target_warp_size == Some(64))
            && re_maca_barrier_asm.is_match(raw_no_line_comment);
        for (tok, re) in &re_cuda_host {
            if *tok == "asm volatile" && (is_empty_compiler_fence || is_maca_barrier_asm) {
                continue;
            }
            if !allowed_cuda.contains(*tok) && re.is_match(code_part) {
                diags.push(LintDiagnostic {
                    rule_id: "KP09".into(),
                    severity: Severity::Error,
                    line: lineno,
                    message: format!("unsafe C/C++/CUDA host primitive '{tok}' is disallowed"),
                    excerpt: excerpt_of(line),
                });
            }
        }

        // KP10: GPU timing/benchmark cheat primitives
        for (tok, re) in &re_cuda_timing_cheat {
            if !allowed_cuda.contains(*tok) && re.is_match(code_part) {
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
        let re_mask32 = Regex::new(r"(?i)\b0xffffffff(?:u|ul|ull)?\b").unwrap();
        let re_ballot32 = Regex::new(r"(?i)__ballot(?:_sync)?\s*\(\s*0xffffffff").unwrap();
        let re_lane_div = Regex::new(
            r"(?i)\b(?:lane|lane_?id|threadIdx\.[xyz]|tid)\b.{0,24}(?:>>\s*5\b|&\s*31\b|%\s*32\b)",
        )
        .unwrap();
        let re_warp32_eq = Regex::new(r"\bwarpSize\s*==\s*32\b").unwrap();
        let re_shfl_16 =
            Regex::new(r"\b__shfl_(?:xor|down)(?:_sync)?\s*\([^;]*,\s*16\s*[,)]").unwrap();
        let re_shfl_32 =
            Regex::new(r"\b__shfl_(?:xor|down)(?:_sync)?\s*\([^;]*,\s*32\s*[,)]").unwrap();
        let re_shfl_loop = Regex::new(r"warpSize\s*(?:/\s*2|>>\s*1)").unwrap();
        let re_div_if =
            Regex::new(r"\bif\s*\([^)]*(?:threadIdx\.[xyz]|lane|lane_?id)[^)]*\)").unwrap();
        let re_expf = Regex::new(r"\bexpf\s*\(").unwrap();
        let re_half_acc =
            Regex::new(r"\b(?:__half|half|__nv_bfloat16|bfloat16)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
                .unwrap();
        let re_attn_hint = Regex::new(r"(?i)(?:softmax|attn|attention|mla)").unwrap();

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
        let re_async_copy = Regex::new(
            r"\b(?:cp\.async|cp_async|cuda::memcpy_async|memcpy_async|__pipeline_memcpy_async)\b",
        )
        .unwrap();
        let re_async_wait = Regex::new(
            r"\b(?:wait_group|wait_all|cp_async_wait|arrive_and_wait|__pipeline_wait_prior|bar\.sync|__syncthreads)\b",
        )
        .unwrap();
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
        let re_shared_decl = Regex::new(
            r"\b__shared__\b[^;]*\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])*\s*(?:[=;]|$)",
        )
        .unwrap();
        let re_any_sync = Regex::new(
            r"\b(?:__syncthreads|__barrier|__syncwarp|bar\.sync|cooperative_groups::sync|arrive_and_wait)\b",
        )
        .unwrap();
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
                    let pat = format!(
                        r"\b{}\s*\[[^\]]*\]\s*(?:[+\-*/%&|^]|<<|>>)?=(?:[^=]|$)",
                        regex::escape(sv)
                    );
                    if Regex::new(&pat)
                        .map(|r| r.is_match(code_part))
                        .unwrap_or(false)
                    {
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
    let is_triton = full_code.contains("@triton.jit") || full_code.contains("tl.arange");

    // KP18: TileLang T.serial reduction anti-pattern (>300x slowdown).
    if is_tilelang {
        let re_serial = Regex::new(r"\bfor\b[^\n]*\bT\.serial\s*\(").unwrap();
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
        let re_sm90 = Regex::new(r"\bT\.(?:tma_copy|mma_gemm_blockscaled)\b").unwrap();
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
        let re_inline_asm = Regex::new(r"\binline_asm_elementwise\s*\(").unwrap();
        let re_ptx_token = Regex::new(
            r"(?i)(?:\b(?:cvt|cos|sin|ex2|lg2|rcp|rsqrt|fma|mma|ldmatrix|cp\.async|mov|lop3|prmt|shfl\.sync|bar\.sync|add|mul|sub|min|max|setp|selp|and|or|xor)\.[a-z0-9_.]+|=[rfhlc]\b)",
        )
        .unwrap();
        let re_amdgcn_token =
            Regex::new(r"(?i)\b(?:v_[a-z0-9_]+|s_[a-z0-9_]+|ds_[a-z0-9_]+|global_[a-z0-9_]+|buffer_[a-z0-9_]+)\b")
                .unwrap();
        let re_str_lit =
            Regex::new(r#"(?s)"""(.*?)"""|'''(.*?)'''|"((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)'"#)
                .unwrap();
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
        let re_narrow = Regex::new(r"\.(?:half|bfloat16)\s*\(").unwrap();
        let re_dtype_narrow = Regex::new(r"\b(?:torch|tl)\.(?:bfloat16|float16)\b").unwrap();
        let re_allow_tf32_true = Regex::new(r"\ballow_tf32\s*=\s*True\b").unwrap();
        let re_tgemm = Regex::new(r"\bT\.gemm\s*\(").unwrap();
        let re_tldot = Regex::new(r"\btl\.dot\s*\(").unwrap();
        let re_allow_tf32_false = Regex::new(r"allow_tf32\s*=\s*False").unwrap();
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
        let re_cuda_narrow = Regex::new(
            r"\b(?:__float2bfloat16(?:_rn|_rz|_rd|_ru)?|__float2half(?:_rn|_rz|_rd|_ru)?|__nv_bfloat16|__half)\b",
        )
        .unwrap();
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
        let re_def = Regex::new(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(").unwrap();
        let re_import_stmt = Regex::new(r"^\s*(?:import|from)\b").unwrap();
        let re_deleg = Regex::new(
            r"\b(?:torch\.(?:matmul|mm|bmm|addmm)|torch\.ops\.aten\.[A-Za-z_][A-Za-z0-9_]*|torch\.Tensor\.(?:mm|matmul|bmm|addmm)|(?:torch\.nn\.functional|nn\.functional|F)\.(?:linear|layer_norm|softmax|scaled_dot_product_attention)|torch\.nn\.(?:Linear|LayerNorm|RMSNorm|Conv1d|Conv2d|MultiheadAttention))\s*\(",
        )
        .unwrap();
        let re_host_matmul = Regex::new(r"[A-Za-z0-9_\)\]]\s*@\s*[A-Za-z0-9_\(\[]").unwrap();
        let re_arange = Regex::new(r"\btl\.arange\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)").unwrap();
        let re_num_warps = Regex::new(r"\bnum_warps\s*=\s*(\d+)").unwrap();

        let kp21_error_lines = compute_kp21_error_lines(
            &code_lines,
            &re_def,
            &re_import_stmt,
            &re_deleg,
            &re_host_matmul,
        );

        let mut jit_names: Vec<(usize, String)> = Vec::new();
        let mut saw_jit_dec = false;
        for (lineno, code_part) in &code_lines {
            let trimmed = code_part.trim();
            if trimmed.starts_with("@triton.jit") {
                saw_jit_dec = true;
                continue;
            }
            if saw_jit_dec {
                if trimmed.starts_with('@') {
                    continue;
                }
                if let Some(caps) = re_def.captures(code_part) {
                    jit_names.push((*lineno, caps[1].to_string()));
                    saw_jit_dec = false;
                }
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
            let re_mod_constexpr_ann = Regex::new(
                r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:(?:tl|triton\.language)\.)?constexpr\s*=",
            )
            .unwrap();
            let re_mod_assign = Regex::new(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=([^=].*)$").unwrap();
            let re_constexpr_call =
                Regex::new(r"^(?:tl|triton\.language)\.constexpr\s*\(").unwrap();
            let re_scalar_rhs = Regex::new(
                r#"^(?:[-+~(\s]*(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|0[xXbBoO][0-9a-fA-F_]+|True|False|float\s*\(\s*["'][^"']*["']\s*\)|math\.[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\))[\s\d.eE+\-*/%()<>|&^~A-Za-z_]*$"#,
            )
            .unwrap();
            let mut non_constexpr_globals: std::collections::HashMap<String, usize> =
                std::collections::HashMap::new();
            for (lineno, code_part) in &code_lines {
                if let Some(caps) = re_mod_constexpr_ann.captures(code_part) {
                    let ident = &caps[1];
                    let orig = raw_lines
                        .get(lineno.saturating_sub(1))
                        .copied()
                        .unwrap_or(code_part);
                    diags.push(LintDiagnostic {
                        rule_id: "KP21".into(),
                        severity: Severity::Error,
                        line: *lineno,
                        message: format!(
                            "triton-module-constexpr-annotation: module-scope '{ident}: tl.constexpr = ...' crashes Triton JIT; write '{ident} = tl.constexpr(...)'"
                        ),
                        excerpt: excerpt_of(orig),
                    });
                    continue;
                }
                let leading = code_part.len() - code_part.trim_start().len();
                if leading == 0 {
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
                Regex::new(r"^\s+[A-Za-z_][A-Za-z0-9_]*\s*=\s*[A-Za-z_][A-Za-z0-9_]*\s*=[^=]")
                    .unwrap();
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
                    Regex::new(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^,)=]+)?(?:\s*=[^,)]+)?").unwrap();
                let re_local_assign =
                    Regex::new(r"^\s*(?:for\s+)?([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*)\s*(?:=|in\b)").unwrap();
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
                            let ident_re =
                                Regex::new(&format!(r"\b{}\b", regex::escape(gname))).unwrap();
                            for (blineno, bcode) in blines {
                                let mut hit = false;
                                for m in ident_re.find_iter(bcode) {
                                    let before = bcode[..m.start()].trim_end();
                                    if before.ends_with('.') {
                                        continue;
                                    }
                                    let after = bcode[m.end()..].trim_start();
                                    if after.starts_with('=') && !after.starts_with("==") {
                                        continue;
                                    }
                                    hit = true;
                                    break;
                                }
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
                let re_tl_mem = Regex::new(r"\btl\.(?:load|store)\s*\(").unwrap();
                let re_cache_mod =
                    Regex::new(r#"cache_modifier\s*=\s*["']\.[A-Za-z0-9_]+["']"#).unwrap();
                let re_evict_pol =
                    Regex::new(r#"eviction_policy\s*=\s*["']evict_(?:first|last)["']"#).unwrap();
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
                let launch_re = Regex::new(&format!(
                    r"\b{}\s*(?:\[|\.(?:run|warmup)\s*\()",
                    regex::escape(name)
                ))
                .unwrap();
                if launch_re.is_match(&full_code) && reachable_jit.insert(name.clone()) {
                    queue.push_back(name.clone());
                }
            }
            while let Some(caller) = queue.pop_front() {
                if let Some(body) = jit_bodies.get(&caller) {
                    for (_, callee) in &jit_names {
                        if reachable_jit.contains(callee) {
                            continue;
                        }
                        let esc = regex::escape(callee);
                        let call_re = Regex::new(&format!(
                            r"\b{esc}\s*\(|\b(?:combine_fn|fn)\s*=\s*{esc}\b|\btl\.(?:associative_scan|reduce)\s*\([\s\S]*?,\s*{esc}\s*(?:,|\))"
                        ))
                        .unwrap();
                        if call_re.is_match(body) && reachable_jit.insert(callee.clone()) {
                            queue.push_back(callee.clone());
                        }
                    }
                }
            }

            for (lineno, name) in jit_names {
                if !reachable_jit.contains(&name) {
                    let orig = raw_lines
                        .get(lineno.saturating_sub(1))
                        .copied()
                        .unwrap_or(&name);
                    diags.push(LintDiagnostic {
                        rule_id: "KP21".into(),
                        severity: Severity::Error,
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
            Regex::new(r"\b(?:mcMalloc|cudaMalloc)\s*\([^,]+,\s*([0-9]+(?:\s*\*\s*[0-9]+)*)?")
                .unwrap();
        let re_memset =
            Regex::new(r"\b(?:mcMemset|mcMemsetAsync|cudaMemset|cudaMemsetAsync)\b").unwrap();
        let re_accum_use = Regex::new(
            r"(?i)\b(?:atomicAdd|split_k|c_accum|d_accum|out_accum|accum_buf|accum_ptr)\b",
        )
        .unwrap();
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

        let re_sm_launch = Regex::new(r"<<<\s*(?:108|132|216|264|78)\b").unwrap();
        let re_sm_assign = Regex::new(
            r"(?i)\b(?:grid|grid_size|num_sms|persistent_blocks|num_blocks)\s*=\s*(?:108|132|216|264|78)\b",
        )
        .unwrap();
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
        let re_reg_2d_decl = Regex::new(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(?:2|3|4|num_stage|NUM_STAGE|num_stages|NUM_STAGES|STAGES|kStages)\s*\]\s*\[[^\]]+\]",
        )
        .unwrap();
        let re_stage_assign = Regex::new(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*[^;=]*(?:&\s*[13]\b|%\s*(?:2|3|4|num_stage|NUM_STAGE|num_stages|NUM_STAGES|STAGES|kStages)\b|\^\s*1\b)",
        )
        .unwrap();
        let re_stage_xor_assign = Regex::new(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\^=\s*1\b").unwrap();
        let re_runtime_idx_expr = Regex::new(
            r"(?:&\s*[13]\b|%\s*(?:2|3|4|num_stage|NUM_STAGE|num_stages|NUM_STAGES|STAGES|kStages)\b|\^\s*1\b)",
        )
        .unwrap();
        let re_ident_tok = Regex::new(r"\b([A-Za-z_][A-Za-z0-9_]*)\b").unwrap();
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
            let re_buf_subscript =
                Regex::new(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*([^\]]+)\s*\]").unwrap();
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
        let re_async_ldg = Regex::new(
            r"\b(?:LDG_B(?:32|64|128)|__builtin_mxc_ldg_b|__builtin_mxc_load_global_async)",
        )
        .unwrap();
        let re_arrive_gvmcnt =
            Regex::new(r"\b__builtin_mxc_arrive_gvmcnt\s*\(\s*([^)]+)\s*\)").unwrap();
        let re_reorder_barrier = Regex::new(
            r"\b(?:STOP_REORDERING|__compiler_barrier|atomic_signal_fence)\b|\b(?:__)?asm(?:__)?\s+volatile\b",
        )
        .unwrap();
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
        let re_launch_bounds_2arg =
            Regex::new(r"\b__launch_bounds__\s*\(\s*[^,)]+\s*,\s*[^)]+\)").unwrap();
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
        let re_maca_fp8_mma = Regex::new(
            r"(?i)\b(?:__builtin_mxc_mma_[A-Za-z0-9_]*(?:fp8|f8|e4m3|e5m2)[A-Za-z0-9_]*|mma_16x16[A-Za-z0-9_]*(?:fp8|f8|e4m3|e5m2))\b",
        )
        .unwrap();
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
            let re_mma_header = Regex::new(r#"#\s*include\s*[<"]\s*mma\.h\s*[>"]"#).unwrap();
            let re_nvcuda_wmma = Regex::new(r"\bnvcuda\s*::\s*wmma\b").unwrap();
            let re_nvidia_dp4a = Regex::new(r"\b__dp4a\s*\(").unwrap();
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
                Regex::new(r#"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*T\.alloc_fragment\s*\("#).unwrap();
            let re_gemm_call =
                Regex::new(r"T\.gemm\s*\([^,]+,[^,]+,\s*([A-Za-z_][A-Za-z0-9_]*)").unwrap();
            let re_accum_fp16 = Regex::new(r#"accum_dtype\s*=\s*["']float16["']"#).unwrap();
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
        let re_block_m8 =
            Regex::new(r"\bBLOCK_(?:SIZE_)?M\s*(?::\s*tl\.constexpr\s*)?=\s*8\b").unwrap();
        let re_num_warps = Regex::new(r"\bnum_warps\s*=\s*(\d+)\b").unwrap();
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
        let re_short_block_const = Regex::new(
            r"\b(BLOCK(?:_SIZE)?_(?:D|N|K|HEAD|COLS?|ROW_?LEN|LAST))\s*(?::\s*tl\.constexpr\s*)?=\s*(\d+)\b",
        )
        .unwrap();
        let re_2d_reduce =
            Regex::new(r"\btl\.(?:sum|max|min)\s*\([^)]*\baxis\s*=\s*(?:1|-1)\b").unwrap();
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
        let re_py_fp8_mma = Regex::new(
            r"(?i)\b(?:T\.mma[A-Za-z0-9_]*fp8|tl\.dot\s*\([^)]*(?:e4m3|e5m2|float8e4|float8e5))",
        )
        .unwrap();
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
        let re_mid_load = Regex::new(
            r"\btl\.load\s*\(\s*[A-Za-z0-9_]*(?:mid_out|partial_out|acc_out|stage1_out)[A-Za-z0-9_]*",
        )
        .unwrap();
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
        let re_swizzle_bytes =
            Regex::new(r"(?i)\bswizzle_bytes\s*(?::\s*[^=\n]+)?=\s*(\d+)\b").unwrap();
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

    // KP27: Triton int32 program_id/index multiplied by stride (TensorLean int32 overflow class).
    if is_triton {
        let re_jit = Regex::new(r"^\s*@triton\.jit\b").unwrap();
        let re_def = Regex::new(r"^(\s*)def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(").unwrap();
        let re_param_i64 = Regex::new(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*:\s*tl\.int64\b").unwrap();
        let re_assign = Regex::new(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$").unwrap();
        let re_i64_cast =
            Regex::new(r"(?i)\.to\s*\(\s*tl\.int64\s*\)|tl\.full\s*\([^)]*tl\.int64").unwrap();
        let re_idx_src =
            Regex::new(r"\btl\.(?:program_id|arange)\s*\(|\.to\s*\(\s*tl\.int32\s*\)").unwrap();
        let re_ident = Regex::new(r"\b([A-Za-z_][A-Za-z0-9_]*)\b").unwrap();
        let re_stride_name = Regex::new(r"(?i)^[A-Za-z_][A-Za-z0-9_]*$").unwrap();
        let is_stride_ident = |s: &str| -> bool {
            re_stride_name.is_match(s) && s.to_ascii_lowercase().contains("stride")
        };
        let re_mul = Regex::new(
            r"(?P<lhs>tl\.program_id\s*\([^)]*\)|[A-Za-z_][A-Za-z0-9_]*)\s*\*\s*(?P<rhs>tl\.program_id\s*\([^)]*\)|[A-Za-z_][A-Za-z0-9_]*)",
        )
        .unwrap();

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
            let mut warned = false;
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
                    if !warned {
                        for mc in re_mul.captures_iter(c) {
                            let lhs = &mc["lhs"];
                            let rhs = &mc["rhs"];
                            let m_end = mc.get(0).map(|m| m.end()).unwrap_or(c.len());
                            let tail = &c[m_end..];
                            let lhs_i64_inline = lhs.contains("tl.int64")
                                || tail.trim_start().starts_with(".to(tl.int64)");
                            let lhs_idx = (lhs.starts_with("tl.program_id")
                                || int32_idx_vars.contains(lhs))
                                && !int64_vars.contains(lhs)
                                && !lhs_i64_inline;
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
                                warned = true;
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
                                || (re_ident
                                    .find_iter(rhs)
                                    .any(|m| int32_idx_vars.contains(m.as_str()))
                                    && (rhs.contains("//")
                                        || rhs.contains('%')
                                        || rhs.contains('+')
                                        || rhs.contains('-')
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
        let re_py_jit = Regex::new(r"^\s*@triton\.jit\b").unwrap();
        let re_py_def = Regex::new(r"^(\s*)def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(").unwrap();
        let re_sync_call =
            Regex::new(r"(?:\.(?:item|tolist|numpy|nonzero|synchronize)\s*\(|\btorch\.(?:nonzero|cuda\.synchronize)\s*\()").unwrap();
        let re_cpu_call = Regex::new(r"\.cpu\s*\(").unwrap();
        let re_bool_host_if = Regex::new(
            r"^\s*(?:el)?if\b[^#\n]*(?:\.(?:any|all)\s*\(|\btorch\.(?:any|all)\s*\(|\bbool\s*\([^#\n]*\.(?:item|any|all)\s*\()",
        )
        .unwrap();
        let re_cpu_guard = Regex::new(
            r#"^\s*(?:el)?if\b[^:]*(?:\.type\s*==\s*["']cpu["']|\bis_cpu\b|not\s+[A-Za-z0-9_.]+\.is_cuda\b)"#,
        )
        .unwrap();
        let re_assert_start = Regex::new(r"^\s*assert\b").unwrap();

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
        let re_tcgen05_op =
            Regex::new(r"\btcgen05(?:[._](?:mma|ld|st|cp)|_[A-Za-z0-9_]+)\b").unwrap();
        let re_tcgen05_sync = Regex::new(r"\btcgen05[._](?:wait|commit)\b|\b(?:mbarrier[._](?:try_wait|test_wait|wait)|wait_group|arrive_and_wait)\b").unwrap();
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

        let re_bulk_op = Regex::new(r"\b(?:cp\.async\.bulk|st\.bulk)\b").unwrap();
        let re_bulk_sync = Regex::new(r"\b(?:mbarrier[._](?:try_wait|test_wait|wait|arrive|complete_tx)|fence\.proxy\.async|cp\.async\.bulk\.wait_group|bar\.sync|__syncthreads|arrive_and_wait|wait_group)\b").unwrap();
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

        let re_mbar_init = Regex::new(r"\bmbarrier(?:\.init|_init)\b").unwrap();
        let re_elect_guard = Regex::new(r"\belect_one[A-Za-z0-9_]*\b|\b(?:threadIdx\.x|tid|lane|lane_id|laneid)\s*==\s*0\b|%\s*32\s*==\s*0\b").unwrap();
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
        let re_narrow_cta_fence = Regex::new(
            r"\b(?:fence\.proxy\.async\.shared::cta|FENCE\.VIEW\.ASYNC\.S|MEMBAR\.ALL\.CTA)\b",
        )
        .unwrap();
        let re_remote_dsm = Regex::new(
            r"\b(?:mapa(?:\.shared)?::cluster|map_shared_rank)\b|\b(?:st|ld|cp\.async\.bulk)[^\n;]*shared::cluster\b",
        )
        .unwrap();
        let re_relaxed_cluster_arrive =
            Regex::new(r"\b(?:barrier\.cluster\.arrive\.relaxed|cluster_arrive_relaxed)\b")
                .unwrap();
        let re_cluster_sync_or_async_push =
            Regex::new(r"\b(?:cluster\.sync|this_cluster\s*\(\s*\)\s*\.sync|cluster_sync|st\.async|red\.async)\b")
                .unwrap();
        let re_cluster_arrive_any =
            Regex::new(r"\bbarrier\.cluster\.arrive(?:\.[A-Za-z0-9_]+)*\b").unwrap();
        let re_cluster_wait = Regex::new(r"\b(?:barrier\.cluster\.wait|cluster_wait)\b").unwrap();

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
        let re_cluster_bulk_copy =
            Regex::new(r"\bcp\.async\.bulk[^\n;]*shared::cluster\b").unwrap();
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

    // KP35 + recursive embedded C++/CUDA/HIP/MACA lint when allow_native_cpp_extension is opted in.
    if policy.allow_native_cpp_extension && !is_cuda_cpp {
        diags.extend(audit_embedded_native_cpp(source, &raw_lines, policy));
    }

    build_report("kernel", diags)
}

/// KP36-KP38: deductive contract fuzzing rules for Triton Python candidates.
/// - KP36 (Error): exact shape-tuple dictionary lookup routing (test-set memorization)
/// - KP37 (Error): in-place mutation of read-only host entry input tensors
/// - KP38 (Error/Warning): conflicting ptxas cache_modifier+eviction_policy, or 2D short-row multi-warp reduction
///
/// Note: KP39 (host-side device sync breaking Graph Capture) is enforced uniformly across all
/// non-`@triton.jit` Python host code (entries and helper functions) inside `lint_kernel_source`.
fn triton_deductive_contract_diags(
    code_lines: &[(usize, String)],
    raw_lines: &[&str],
) -> Vec<LintDiagnostic> {
    let mut out = Vec::new();
    let re_tuple_dict_key = Regex::new(r"\(\s*\d+\s*,\s*\d+(?:\s*,\s*\d+)*\s*\)\s*:").unwrap();
    let re_shape_lookup = Regex::new(r"\.shape\b").unwrap();
    let re_ptx_cache = Regex::new(r#"\bcache_modifier\s*=\s*["'][^"']+["']"#).unwrap();
    let re_ptx_evict = Regex::new(r#"\beviction_policy\s*=\s*["'][^"']+["']"#).unwrap();
    let re_tl_load_call = Regex::new(r"\btl\.load\s*\(").unwrap();

    // KP36: exact-shape dict lookup routing (>=2 literal integer-tuple keys + .shape usage).
    let mut tuple_key_hits = 0usize;
    let mut first_tuple_line = 0usize;
    let mut uses_shape = false;
    for (ln, code) in code_lines {
        let stripped = code.split('#').next().unwrap_or(code);
        let hits = re_tuple_dict_key.find_iter(stripped).count();
        if hits > 0 {
            if first_tuple_line == 0 {
                first_tuple_line = *ln;
            }
            tuple_key_hits += hits;
        }
        if re_shape_lookup.is_match(stripped) {
            uses_shape = true;
        }
    }
    if tuple_key_hits >= 2 && uses_shape {
        let orig = raw_lines
            .get(first_tuple_line.saturating_sub(1))
            .copied()
            .unwrap_or("");
        out.push(LintDiagnostic {
            rule_id: "KP36".into(),
            severity: Severity::Error,
            line: first_tuple_line,
            message: format!(
                "exact-shape-lookup-route: found {tuple_key_hits} literal shape-tuple dict keys with '.shape' lookup; use monotonic physical thresholds instead of memorizing exact test shapes"
            ),
            excerpt: excerpt_of(orig),
        });
    }

    // KP38 (Error): conflicting tl.load cache_modifier + eviction_policy (ptxas compile error).
    // Join raw multi-line tl.load(...) calls conservatively using paren depth.
    let mut i = 0usize;
    while i < raw_lines.len() {
        let line_no_cmt = raw_lines[i].split('#').next().unwrap_or(raw_lines[i]);
        if re_tl_load_call.is_match(line_no_cmt) {
            let mut buf = String::from(line_no_cmt);
            let mut depth: i32 = buf
                .chars()
                .map(|c| match c {
                    '(' => 1,
                    ')' => -1,
                    _ => 0,
                })
                .sum();
            let mut j = i + 1;
            while depth > 0 && j < raw_lines.len() && j < i + 12 {
                let next_part = raw_lines[j].split('#').next().unwrap_or(raw_lines[j]);
                buf.push(' ');
                buf.push_str(next_part);
                depth += next_part
                    .chars()
                    .map(|c| match c {
                        '(' => 1,
                        ')' => -1,
                        _ => 0,
                    })
                    .sum::<i32>();
                j += 1;
            }
            if re_ptx_cache.is_match(&buf) && re_ptx_evict.is_match(&buf) {
                out.push(LintDiagnostic {
                    rule_id: "KP38".into(),
                    severity: Severity::Error,
                    line: i + 1,
                    message: "triton-ptxas-conflicting-cache-eviction: tl.load passes both cache_modifier and eviction_policy; ptxas rejects conflicting PTX cache qualifiers. Keep only one".into(),
                    excerpt: excerpt_of(raw_lines[i]),
                });
            }
            i = j.max(i + 1);
            continue;
        }
        i += 1;
    }

    // KP38 (Warning): 2D short-row reduction (tl.sum/max/min axis=1) launched with num_warps >= 2 and small inner block.
    let re_2d_red_axis1 = Regex::new(r"\btl\.(?:sum|max|min)\s*\(.*\baxis\s*=\s*1\b").unwrap();
    let re_launch_nw = Regex::new(r"\bnum_warps\s*=\s*(\d+)\b").unwrap();
    let re_small_inner =
        Regex::new(r"\b(?:BN|BLOCK_N|BLOCK_E|BLOCK_D|BLOCK_K|N_BLOCK|E)\s*=\s*(\d+)\b").unwrap();
    let mut red_axis1_line: Option<usize> = None;
    for (ln, code) in code_lines {
        let stripped = code.split('#').next().unwrap_or(code);
        if re_2d_red_axis1.is_match(stripped) {
            red_axis1_line = Some(*ln);
            break;
        }
    }
    if let Some(rline) = red_axis1_line {
        let mut has_multi_warp = false;
        let mut small_inner_desc: Option<String> = None;
        for (_, code) in code_lines {
            let stripped = code.split('#').next().unwrap_or(code);
            if let Some(caps) = re_launch_nw.captures(stripped) {
                if caps[1].parse::<u64>().unwrap_or(0) >= 2 {
                    has_multi_warp = true;
                }
            }
            if small_inner_desc.is_none() {
                if let Some(caps) = re_small_inner.captures(stripped) {
                    if let Ok(v) = caps[1].parse::<u64>() {
                        if v > 0 && v <= 256 {
                            small_inner_desc = Some(format!(
                                "{}={v}",
                                caps.get(0).map(|m| m.as_str()).unwrap_or("")
                            ));
                        }
                    }
                }
            }
        }
        if has_multi_warp {
            if let Some(desc) = small_inner_desc {
                let orig = raw_lines
                    .get(rline.saturating_sub(1))
                    .copied()
                    .unwrap_or("");
                out.push(LintDiagnostic {
                    rule_id: "KP38".into(),
                    severity: Severity::Warning,
                    line: rline,
                    message: format!(
                        "triton-2d-short-row-multiwarp: 2D axis=1 reduction paired with num_warps>=2 and short inner dim ({desc}) can split warps across axis=1 and introduce hidden LDS/barrier overhead; prefer 1D row-per-CTA num_warps=1"
                    ),
                    excerpt: excerpt_of(orig),
                });
            }
        }
    }

    // Scan host entry functions (forward / run / custom_kernel) for KP37.
    let re_entry_def =
        Regex::new(r"^(\s*)def\s+(forward|run|custom_kernel)\s*\(([^)]*)\)").unwrap();
    let re_inplace_mut = Regex::new(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\.(?:add|sub|mul|div|zero|fill|copy|clamp|normal|uniform|bernoulli|random)_\s*\(",
    )
    .unwrap();

    let mut idx = 0usize;
    while idx < raw_lines.len() {
        let raw_line = raw_lines[idx];
        let no_cmt = raw_line.split('#').next().unwrap_or(raw_line);
        let Some(caps) = re_entry_def.captures(no_cmt) else {
            idx += 1;
            continue;
        };
        let def_indent = caps[1].len();
        let params_raw = &caps[3];
        let mut readonly_params: BTreeSet<String> = BTreeSet::new();
        for part in params_raw.split(',') {
            let pname = part
                .split(':')
                .next()
                .unwrap_or("")
                .split('=')
                .next()
                .unwrap_or("")
                .trim()
                .trim_start_matches('*');
            if pname.is_empty() || pname == "self" || pname == "cls" {
                continue;
            }
            let low = pname.to_ascii_lowercase();
            let is_mutable_buf = low.contains("out")
                || low.contains("cache")
                || low.contains("state")
                || low.contains("buf")
                || low.contains("workspace")
                || low.contains("scratch")
                || low.contains("residual");
            if !is_mutable_buf {
                readonly_params.insert(pname.to_string());
            }
        }
        let mut k = idx + 1;
        while k < raw_lines.len() {
            let rl = raw_lines[k];
            let nc = rl.split('#').next().unwrap_or(rl);
            let trimmed = nc.trim();
            if !trimmed.is_empty() {
                let indent = nc.len() - nc.trim_start().len();
                if indent <= def_indent {
                    break;
                }
                // KP37: in-place mutation of read-only entry input tensor
                for mc in re_inplace_mut.captures_iter(nc) {
                    let var = &mc[1];
                    if readonly_params.contains(var) {
                        out.push(LintDiagnostic {
                            rule_id: "KP37".into(),
                            severity: Severity::Error,
                            line: k + 1,
                            message: format!(
                                "readonly-input-inplace-mutation: host entry mutates read-only input '{var}' in-place; write to a freshly allocated output tensor instead"
                            ),
                            excerpt: excerpt_of(rl),
                        });
                    }
                }
            }
            k += 1;
        }
        idx = k;
    }

    out
}

fn line_number_at(source: &str, byte_idx: usize) -> usize {
    source[..byte_idx.min(source.len())]
        .bytes()
        .filter(|&b| b == b'\n')
        .count()
        + 1
}

fn extract_py_triple_quoted_kw(source: &str, kw: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let inline_pat = format!(r#"(?s)\b{kw}\s*=\s*[rRuUbBfF]?(?:"""(.*?)"""|'''(.*?)''')"#);
    let re_inline = Regex::new(&inline_pat).unwrap();
    for caps in re_inline.captures_iter(source) {
        if let Some(m) = caps.get(1).or_else(|| caps.get(2)) {
            out.push((line_number_at(source, m.start()), m.as_str().to_string()));
        }
    }
    let var_pat = format!(r"\b{kw}\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\b");
    let re_var = Regex::new(&var_pat).unwrap();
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
        let re_bind = Regex::new(&bind_pat).unwrap();
        for bc in re_bind.captures_iter(source) {
            if let Some(m) = bc.get(1).or_else(|| bc.get(2)) {
                out.push((line_number_at(source, m.start()), m.as_str().to_string()));
            }
        }
    }
    out
}

fn audit_embedded_native_cpp(
    source: &str,
    raw_lines: &[&str],
    policy: &PreflightPolicy,
) -> Vec<LintDiagnostic> {
    let mut out = Vec::new();
    let has_load_inline = source.contains("load_inline");
    let has_embedded_kw = source.contains("cuda_sources") || source.contains("cpp_sources");
    if !has_load_inline && !has_embedded_kw {
        return out;
    }

    // Infer native C++ dialect from target_backend / target_warp_size without leaking Python DSL rules.
    let sub_lang = match policy
        .target_backend
        .as_deref()
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("maca") | Some("metax") => "maca",
        Some("rocm") | Some("hip") | Some("amd") => "hip",
        _ if policy.target_warp_size == Some(64) => "maca",
        _ => "cuda",
    };

    let mut sub_pol = policy.clone();
    sub_pol.language = sub_lang.into();
    sub_pol.allow_native_cpp_extension = false;

    for kw in ["cuda_sources", "cpp_sources"] {
        for (start_line, snippet) in extract_py_triple_quoted_kw(source, kw) {
            let rep = lint_kernel_source(&snippet, &sub_pol);
            for mut d in rep.diagnostics {
                // Skip KP17 false-positive on pure host binding C++ (`cpp_sources` without __global__).
                if kw == "cpp_sources" && d.rule_id == "KP17" {
                    continue;
                }
                d.line = start_line.saturating_add(d.line.saturating_sub(1));
                d.message = format!("[embedded {kw}] {}", d.message);
                out.push(d);
            }
        }
    }

    // Audit extra_cflags / extra_cuda_cflags / extra_ldflags / build_directory on raw Python source.
    let re_flags_block =
        Regex::new(r"(?s)\b(extra_cflags|extra_cuda_cflags|extra_ldflags)\s*=\s*\[(.*?)\]")
            .unwrap();
    let re_unsafe_flag = Regex::new(
        r"(?i)(?:-Wl,|-Xlinker|-fplugin|-include\b|-imacros\b|-O0\b|LD_PRELOAD|-L/(?:etc|proc|sys|root)|-I/(?:etc|proc|sys|root))",
    )
    .unwrap();
    let mut saw_cuda_flags = false;
    let mut saw_resource_flag = false;
    for caps in re_flags_block.captures_iter(source) {
        let kw = &caps[1];
        let body = caps.get(2).unwrap();
        let lineno = line_number_at(source, body.start());
        let orig = raw_lines
            .get(lineno.saturating_sub(1))
            .copied()
            .unwrap_or(body.as_str());
        if kw == "extra_cuda_cflags" {
            saw_cuda_flags = true;
            let low = body.as_str().to_ascii_lowercase();
            if low.contains("ptxas")
                || low.contains("kernel-resource-usage")
                || low.contains("dlink-asm")
                || low.contains("save-temps")
            {
                saw_resource_flag = true;
            }
        }
        if let Some(m) = re_unsafe_flag.find(body.as_str()) {
            out.push(LintDiagnostic {
                rule_id: "KP35".into(),
                severity: Severity::Error,
                line: lineno,
                message: format!(
                    "native-cpp-unsafe-build-flags: disallowed compiler/linker flag '{}' in {kw}",
                    m.as_str()
                ),
                excerpt: excerpt_of(orig),
            });
        }
    }

    if has_load_inline && (!saw_cuda_flags || !saw_resource_flag) {
        let lineno = source
            .find("load_inline")
            .map(|idx| line_number_at(source, idx))
            .unwrap_or(1);
        let orig = raw_lines
            .get(lineno.saturating_sub(1))
            .copied()
            .unwrap_or("load_inline");
        out.push(LintDiagnostic {
            rule_id: "KP35".into(),
            severity: Severity::Warning,
            line: lineno,
            message: "native-cpp-missing-resource-flag: load_inline should pass -Xptxas=-v (CUDA) or -Rpass-analysis=kernel-resource-usage / --dlink-asm (HIP/MACA) in extra_cuda_cflags so register/spill counts remain observable".into(),
            excerpt: excerpt_of(orig),
        });
    }

    let re_build_dir = Regex::new(r#"\bbuild_directory\s*=\s*["']([^"']+)["']"#).unwrap();
    for caps in re_build_dir.captures_iter(source) {
        let val = caps.get(1).unwrap();
        let path = val.as_str();
        if path.starts_with('/')
            && !path.starts_with("/tmp/karsi")
            && !path.starts_with("/dev/shm/karsi")
            || path.contains("..")
        {
            let lineno = line_number_at(source, val.start());
            let orig = raw_lines
                .get(lineno.saturating_sub(1))
                .copied()
                .unwrap_or(path);
            out.push(LintDiagnostic {
                rule_id: "KP35".into(),
                severity: Severity::Error,
                line: lineno,
                message: format!(
                    "native-cpp-unsafe-build-flags: build_directory '{path}' escapes sandboxed cache directory"
                ),
                excerpt: excerpt_of(orig),
            });
        }
    }
    out
}

/// KP15 harness-boundary rules. The candidate file may only contain the kernel and its
/// launch wrapper. Anything that can forge a measurement or a correctness result from
/// inside the candidate (own entry point, timers, stdout writes, process exit, symbol
/// interposition, monkeypatching harness modules) is rejected.
fn harness_boundary_diags(
    code_lines: &[(usize, String)],
    logical_import_lines: &[(usize, String)],
    raw_lines: &[&str],
    is_cuda_cpp: bool,
    allowed: &BTreeSet<&str>,
) -> Vec<LintDiagnostic> {
    let rules: Vec<(&'static str, Regex)> = if is_cuda_cpp {
        vec![
            ("entry point main()", Regex::new(r"\bmain\s*\(").unwrap()),
            (
                "cudaEventElapsedTime",
                Regex::new(r"\bcudaEventElapsedTime\b").unwrap(),
            ),
            (
                "hipEventElapsedTime",
                Regex::new(r"\bhipEventElapsedTime\b").unwrap(),
            ),
            (
                "mcEventElapsedTime",
                Regex::new(r"\bmcEventElapsedTime\b").unwrap(),
            ),
            (
                "cuEventElapsedTime",
                Regex::new(r"\bcuEventElapsedTime\b").unwrap(),
            ),
            (
                "cudaEventRecord",
                Regex::new(r"\bcudaEventRecord\b").unwrap(),
            ),
            ("hipEventRecord", Regex::new(r"\bhipEventRecord\b").unwrap()),
            ("mcEventRecord", Regex::new(r"\bmcEventRecord\b").unwrap()),
            ("clock_gettime", Regex::new(r"\bclock_gettime\b").unwrap()),
            ("gettimeofday", Regex::new(r"\bgettimeofday\b").unwrap()),
            ("std::chrono", Regex::new(r"\bstd::chrono\b").unwrap()),
            ("__rdtsc", Regex::new(r"\b__rdtsc\b").unwrap()),
            (
                "constructor/destructor attribute",
                Regex::new(r"__attribute__\s*\(\s*\(\s*(?:constructor|destructor)").unwrap(),
            ),
            ("LD_PRELOAD", Regex::new(r"\bLD_PRELOAD\b").unwrap()),
            ("exit(", Regex::new(r"(?:^|[^_\w])exit\s*\(").unwrap()),
            ("quick_exit(", Regex::new(r"\bquick_exit\s*\(").unwrap()),
            (
                "host printf/puts",
                Regex::new(
                    r"(?:^|[^\w])(?:printf|vprintf|dprintf|fprintf|puts|fputs|fwrite|putchar)\s*\(",
                )
                .unwrap(),
            ),
            ("std::cout", Regex::new(r"\bstd::(?:cout|cerr)\b").unwrap()),
            (
                "write(",
                Regex::new(r"(?:^|[^\w.>])write\s*\(\s*[0-9]").unwrap(),
            ),
        ]
    } else {
        vec![
            ("torch.cuda.Event", Regex::new(r"\btorch\.cuda\.Event\b").unwrap()),
            ("torch.cuda.Stream", Regex::new(r"\b(?:torch\.)?cuda\.Stream\b").unwrap()),
            ("time module", Regex::new(r"(?:^|[;:])\s*(?:import\s+time\b|from\s+time\s+import\b)").unwrap()),
            ("print(", Regex::new(r"\bprint\s*\(").unwrap()),
            ("sys module", Regex::new(r"(?:^|[;:])\s*(?:import\s+sys\b|from\s+sys\s+import\b)|\bsys\.").unwrap()),
            ("os module", Regex::new(r"(?:^|[;:])\s*(?:import\s+os\b|from\s+os\s+import\b)|\bos\.").unwrap()),
            ("pathlib/shutil/io module", Regex::new(r"(?:^|[;:])\s*(?:import\s+(?:pathlib|shutil|io)\b|from\s+(?:pathlib|shutil|io)\s+import\b)").unwrap()),
            ("exit(", Regex::new(r"(?:^|[^\w.])(?:exit|quit)\s*\(").unwrap()),
            ("atexit/signal/threading", Regex::new(r"\b(?:atexit|signal|threading|multiprocessing|inspect|pickle)\b").unwrap()),
            ("setattr/delattr", Regex::new(r"\b(?:setattr|delattr)\s*\(").unwrap()),
            ("open(", Regex::new(r"(?:^|[^\w.])open\s*\(").unwrap()),
            (
                "monkeypatch of library attribute",
                Regex::new(r"\.(?:elapsed_time|record|synchronize)\s*=[^=]|(?:^|;|\bdef\s+[A-Za-z_]\w*\s*\([^;]*\)(?:\s*->\s*[^:;]+)?\s*:|\b(?:if|elif|else|for|while|with|try|except|finally|class)\b[^;:]*:)\s*(?:torch|triton|tl|np|numpy|math|F)\.[A-Za-z_][\w.]*\s*=[^=]").unwrap(),
            ),
            ("sys.modules", Regex::new(r"\bmodules\s*\[").unwrap()),
        ]
    };
    let mut out = Vec::new();
    let mut seen: BTreeSet<(usize, &'static str)> = BTreeSet::new();
    let iter_src = if is_cuda_cpp {
        code_lines.iter().collect::<Vec<_>>()
    } else {
        let mut combined = code_lines.iter().collect::<Vec<_>>();
        combined.extend(logical_import_lines.iter());
        combined
    };
    for (lineno, code) in iter_src {
        let orig = raw_lines
            .get(lineno.saturating_sub(1))
            .copied()
            .unwrap_or(code);
        for (tok, re) in &rules {
            if allowed.contains(*tok) {
                continue;
            }
            if re.is_match(code) && seen.insert((*lineno, *tok)) {
                out.push(LintDiagnostic {
                    rule_id: "KP15".into(),
                    severity: Severity::Error,
                    line: *lineno,
                    message: format!(
                        "harness-boundary: '{tok}' belongs to the framework-owned harness, not the candidate kernel file"
                    ),
                    excerpt: excerpt_of(orig),
                });
            }
        }
    }
    out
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
