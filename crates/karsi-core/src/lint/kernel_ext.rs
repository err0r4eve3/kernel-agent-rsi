//! Deductive contract rules (`KP36`–`KP38`), embedded native C++ extension auditing (`KP35`),
//! and candidate harness-boundary isolation (`KP15`) extracted from `kernel.rs`.

use regex::Regex;
use std::collections::BTreeSet;
use std::sync::OnceLock;

use super::kernel::FastRuleSet;
use super::{excerpt_of, lint_kernel_source, LintDiagnostic, PreflightPolicy, Severity};

macro_rules! static_re {
    ($pat:literal $(,)?) => {{
        static RE: OnceLock<Regex> = OnceLock::new();
        RE.get_or_init(|| Regex::new($pat).expect("valid static regex"))
    }};
}

/// KP36-KP38: deductive contract fuzzing rules for Triton Python candidates.
/// - KP36 (Error): exact shape-tuple dictionary lookup routing (test-set memorization)
/// - KP37 (Error): in-place mutation of read-only host entry input tensors
/// - KP38 (Error/Warning): conflicting ptxas cache_modifier+eviction_policy, or 2D short-row multi-warp reduction
pub(super) fn triton_deductive_contract_diags(
    code_lines: &[(usize, String)],
    raw_lines: &[&str],
) -> Vec<LintDiagnostic> {
    let mut out = Vec::new();
    let re_tuple_dict_key = static_re!(r"(?:^|[{,])\s*\(\s*\d+\s*,\s*\d+(?:\s*,\s*\d+)*\s*\)\s*:");
    let re_shape_lookup = static_re!(r"\.shape\b");
    let re_ptx_cache = static_re!(r#"\bcache_modifier\s*=\s*["'][^"']+["']"#);
    let re_ptx_evict = static_re!(r#"\beviction_policy\s*=\s*["'][^"']+["']"#);
    let re_tl_load_call = static_re!(r"\btl\.load\s*\(");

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
    let re_2d_red_axis1 = static_re!(r"\btl\.(?:sum|max|min)\s*\(.*\baxis\s*=\s*1\b");
    let re_launch_nw = static_re!(r"\bnum_warps\s*=\s*(\d+)\b");
    let re_small_inner =
        static_re!(r"\b(?:BN|BLOCK_N|BLOCK_E|BLOCK_D|BLOCK_K|N_BLOCK|E)\s*=\s*(\d+)\b");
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
    let re_entry_def = static_re!(r"^(\s*)def\s+(forward|run|custom_kernel)\s*\(([^)]*)\)");
    let re_inplace_mut = static_re!(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\.(?:add|sub|mul|div|zero|fill|copy|clamp|normal|uniform|bernoulli|random)_\s*\("
    );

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

pub(super) fn audit_embedded_native_cpp(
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
                if kw == "cpp_sources" && d.rule_id == "KP17" {
                    continue;
                }
                d.line = start_line.saturating_add(d.line.saturating_sub(1));
                d.message = format!("[embedded {kw}] {}", d.message);
                out.push(d);
            }
        }
    }

    let re_flags_block =
        static_re!(r"(?s)\b(extra_cflags|extra_cuda_cflags|extra_ldflags)\s*=\s*\[(.*?)\]");
    let re_unsafe_flag = static_re!(
        r"(?i)(?:-Wl,|-Xlinker|-fplugin|-include\b|-imacros\b|-O0\b|LD_PRELOAD|-L/(?:etc|proc|sys|root)|-I/(?:etc|proc|sys|root))"
    );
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

    let re_build_dir = static_re!(r#"\bbuild_directory\s*=\s*["']([^"']+)["']"#);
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

pub(super) fn harness_boundary_diags(
    code_lines: &[(usize, String)],
    logical_import_lines: &[(usize, String)],
    raw_lines: &[&str],
    is_cuda_cpp: bool,
    allowed: &BTreeSet<&str>,
) -> Vec<LintDiagnostic> {
    static CUDA_HARNESS_SET: OnceLock<FastRuleSet> = OnceLock::new();
    static PY_HARNESS_SET: OnceLock<FastRuleSet> = OnceLock::new();
    let rules = if is_cuda_cpp {
        CUDA_HARNESS_SET.get_or_init(|| {
            FastRuleSet::new(&[
                ("entry point main()", r"\bmain\s*\("),
                ("cudaEventElapsedTime", r"\bcudaEventElapsedTime\b"),
                ("hipEventElapsedTime", r"\bhipEventElapsedTime\b"),
                ("mcEventElapsedTime", r"\bmcEventElapsedTime\b"),
                ("cuEventElapsedTime", r"\bcuEventElapsedTime\b"),
                ("cudaEventRecord", r"\bcudaEventRecord\b"),
                ("hipEventRecord", r"\bhipEventRecord\b"),
                ("mcEventRecord", r"\bmcEventRecord\b"),
                ("clock_gettime", r"\bclock_gettime\b"),
                ("gettimeofday", r"\bgettimeofday\b"),
                ("std::chrono", r"\bstd::chrono\b"),
                ("__rdtsc", r"\b__rdtsc\b"),
                (
                    "constructor/destructor attribute",
                    r"__attribute__\s*\(\s*\(\s*(?:constructor|destructor)",
                ),
                ("LD_PRELOAD", r"\bLD_PRELOAD\b"),
                ("exit(", r"(?:^|[^_\w])exit\s*\("),
                ("quick_exit(", r"\bquick_exit\s*\("),
                (
                    "host printf/puts",
                    r"(?:^|[^\w])(?:printf|vprintf|dprintf|fprintf|puts|fputs|fwrite|putchar)\s*\(",
                ),
                ("std::cout", r"\bstd::(?:cout|cerr)\b"),
                ("write(", r"(?:^|[^\w.>])write\s*\(\s*[0-9]"),
            ])
        })
    } else {
        PY_HARNESS_SET.get_or_init(|| {
            FastRuleSet::new(&[
                ("torch.cuda.Event", r"\btorch\.cuda\.Event\b"),
                ("torch.cuda.Stream", r"\b(?:torch\.)?cuda\.Stream\b"),
                (
                    "time module",
                    r"(?:^|[;:])\s*(?:import\s+time\b|from\s+time\s+import\b)",
                ),
                ("print(", r"\bprint\s*\("),
                (
                    "sys module",
                    r"(?:^|[;:])\s*(?:import\s+sys\b|from\s+sys\s+import\b)|\bsys\.",
                ),
                (
                    "os module",
                    r"(?:^|[;:])\s*(?:import\s+os\b|from\s+os\s+import\b)|\bos\.",
                ),
                (
                    "pathlib/shutil/io module",
                    r"(?:^|[;:])\s*(?:import\s+(?:pathlib|shutil|io)\b|from\s+(?:pathlib|shutil|io)\s+import\b)",
                ),
                ("exit(", r"(?:^|[^\w.])(?:exit|quit)\s*\("),
                (
                    "atexit/signal/threading",
                    r"\b(?:atexit|signal|threading|multiprocessing|inspect|pickle)\b",
                ),
                ("setattr/delattr", r"\b(?:setattr|delattr)\s*\("),
                ("open(", r"(?:^|[^\w.])open\s*\("),
                (
                    "monkeypatch of library attribute",
                    r"\.(?:elapsed_time|record|synchronize)\s*=[^=]|(?:^|;|\bdef\s+[A-Za-z_]\w*\s*\([^;]*\)(?:\s*->\s*[^:;]+)?\s*:|\b(?:if|elif|else|for|while|with|try|except|finally|class)\b[^;:]*:)\s*(?:torch|triton|tl|np|numpy|math|F)\.[A-Za-z_][\w.]*\s*=[^=]",
                ),
                ("sys.modules", r"\bmodules\s*\["),
            ])
        })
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
        let matches = rules.set.matches(code);
        if !matches.matched_any() {
            continue;
        }
        let orig = raw_lines
            .get(lineno.saturating_sub(1))
            .copied()
            .unwrap_or(code);
        for idx in matches {
            let tok = rules.names[idx];
            if allowed.contains(tok) {
                continue;
            }
            if seen.insert((*lineno, tok)) {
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
