//! Four-Domain Abstract Interpretation Engine (`KP49`–`KP52`) for Triton Python & CUDA/HIP/MACA C++.
//!
//! Domains:
//! - `KP49` (Domain 1 — Triton ABI, Decorator Type System & Tile Geometry):
//!   * Undecorated Python function directly invoking device-only `tl.*` primitives (`Severity::Error`).
//!   * AST branch-sensitive `tl.dot` tile geometry (`min(..., next_power_of_2(dim))` without `max(..., 16)`
//!     in `IfExp` branches, or `min(dynamic_dim, CONST)` without power-of-two rounding).
//!   * Python scalar kernel hyperparameter invoking tensor `.to(...)` method instead of `tl.cast`.
//! - `KP50` (Domain 2 — Intra-Procedural SSA 32/64-Bit Pointer-Offset Bitwidth Lattice):
//!   * Monotone 4-point lattice `{ConstSmall, I32Idx, I32StrideOrDim, I64Safe}` across Triton AST statements,
//!     preserving 32-bit taint across `[:, None]` / `tl.expand_dims` broadcasts and rejecting post-multiply
//!     `(i32_a * i32_b).to(tl.int64)` late casts.
//!   * C++ `__global__`/`__device__` 32-bit `int` stride parameter signatures and 32-bit derived tile/ternary
//!     offset multiplications (`(? 0 : 128 * bidb) * h * d`).
//! - `KP51` (Domain 3 — Hardware LDS/SMEM Symbolic Capacity, Cross-Wave Barrier CFG & Host Stream Contract):
//!   * `@triton.autotune` static shared-memory lower bound exceeding backend LDS ceiling (64 KiB ROCm/MACA,
//!     227 KiB CUDA) without `prune_configs_by` / `check_shared_mem`.
//!   * Intra-kernel global `tl.atomic_*` write followed by `tl.load` from the same pointer without
//!     an intervening `tl.debug_barrier()`.
//!   * PyTorch/ATen C++ kernel launch omitting explicit 4th `stream` parameter (`<<<grid, block>>>` default
//!     stream 0 hazard), split chevron `<<<... > > >`, and `__CUDACC_VER_MAJOR__ == N && MINOR >= M` trap.
//! - `KP52` (Domain 4 — Numerical Precision Preservation, Guard Dominance & Split-Bound Invariants):
//!   * Expression-level guard dominance for `tl.exp(a - b)` / `tl.exp2(a - b)` over `-inf`-masked maxima.
//!   * Unpromoted low-precision product reductions `tl.sum(a * b)` in `@triton.jit`.
//!   * Host allocation of normalization statistics (`mean`/`rstd`/`var`/`invstd`/`lse`) using `input.dtype`
//!     without `float32` promotion.
//!   * Unclamped split-K loop upper bounds `range(pid * step, (pid + 1) * step)` and C++ integer floor-division
//!     scale/tile grid counts `n / granularity`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use regex::Regex;

use super::py_ast::{AssignTarget, BinOp, PyExpr, PyFunc, PyModule, PyStmt};
use crate::lint::{excerpt_of, LintDiagnostic, PreflightPolicy, Severity};

macro_rules! static_re {
    ($pat:literal $(,)?) => {{
        static RE: OnceLock<Regex> = OnceLock::new();
        RE.get_or_init(|| Regex::new($pat).expect("valid static regex"))
    }};
}

const DEVICE_ONLY_TL_CALLS: &[&str] = &[
    "program_id",
    "num_programs",
    "arange",
    "load",
    "store",
    "atomic_add",
    "atomic_max",
    "atomic_min",
    "atomic_cas",
    "atomic_xchg",
    "atomic_and",
    "atomic_or",
    "atomic_xor",
    "make_block_ptr",
    "make_tensor_descriptor",
    "debug_barrier",
];

/// Entry point for Python + Triton four-domain abstract interpretation.
pub fn verify_python_abstract_domains(
    source: &str,
    module: &PyModule,
    raw_lines: &[&str],
    policy: &PreflightPolicy,
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    check_domain1_triton_abi_and_tiles(source, module, raw_lines, policy, diags, dedup);
    check_domain2_triton_ssa_bitwidth(source, module, raw_lines, diags, dedup);
    check_domain3_triton_lds_and_barriers(module, raw_lines, policy, diags, dedup);
    check_domain4_triton_precision_and_bounds(module, raw_lines, diags, dedup);
}

/// Entry point for Native CUDA / HIP / MACA C++ abstract interpretation domains.
pub fn verify_cpp_abstract_domains(
    code_lines: &[(usize, String)],
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
) {
    check_domain2_cpp_ssa_bitwidth(code_lines, raw_lines, diags);
    check_domain3_cpp_stream_and_launch(code_lines, raw_lines, diags);
    check_domain4_cpp_ceil_div_bounds(code_lines, raw_lines, diags);
}

// ============================================================================
// Domain 1 (`KP49`): Triton JIT ABI, Decorator Type System & Tile Geometry
// ============================================================================

fn check_domain1_triton_abi_and_tiles(
    source: &str,
    module: &PyModule,
    raw_lines: &[&str],
    policy: &PreflightPolicy,
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    // 1e. Hopper TMA `tl.make_tensor_descriptor` invoked unconditionally on non-TMA MACA backend.
    let backend_low = policy
        .target_backend
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();
    if (backend_low.contains("maca") || backend_low.contains("metax"))
        && source.contains("tl.make_tensor_descriptor(")
        && !source.contains("supports_tma")
        && !source.contains("has_tma")
    {
        for (idx, rl) in raw_lines.iter().enumerate() {
            let no_cmt = rl.split('#').next().unwrap_or(rl);
            if no_cmt.contains("tl.make_tensor_descriptor(")
                && dedup.insert(("KP49".into(), idx + 1, "maca_tma_desc".into()))
            {
                diags.push(LintDiagnostic {
                    rule_id: "KP49".into(),
                    severity: Severity::Warning,
                    line: idx + 1,
                    message: "maca-unsupported-tma-tensor-descriptor: `tl.make_tensor_descriptor` requires SM90+ TMA hardware unavailable on MetaX MACA; guard with TMA capability check or pointer block fallback".into(),
                    excerpt: excerpt_of(rl),
                });
                break;
            }
        }
    }

    // 1f. Host kernel launch passing `T.stride(0)` / `T.stride(-2)` without `T.stride(1)` / `T.stride(-1)` or `T.contiguous()`.
    for host_fn in module.funcs.values().chain(module.methods.values()) {
        if !host_fn.is_triton_jit && !host_fn.has_input_guard {
            check_host_partial_2d_stride_launch(
                &host_fn.body,
                &host_fn.name,
                raw_lines,
                diags,
                dedup,
            );
        }
    }
    // 1a. Undecorated function directly calling device-only `tl.*` primitives (`Severity::Error`).
    for func in module.funcs.values() {
        if !func.decorators.is_empty() || func.is_triton_jit {
            continue;
        }
        // Exempt functions explicitly wrapped via functional call `jit(fn_name` or `autotune(...)(fn_name`.
        if is_functionally_jit_wrapped(source, &func.name) {
            continue;
        }
        if let Some((call_line, prim)) = find_first_device_tl_call(&func.body) {
            let report_line = func.line.max(1);
            if dedup.insert(("KP49".into(), report_line, format!("no_jit:{}", func.name))) {
                let orig = raw_lines
                    .get(report_line.saturating_sub(1))
                    .copied()
                    .unwrap_or("");
                diags.push(LintDiagnostic {
                    rule_id: "KP49".into(),
                    severity: Severity::Error,
                    line: report_line,
                    message: format!(
                        "missing-triton-jit-decorator: function '{}' invokes device primitive `tl.{prim}` (line {call_line}) without `@triton.jit` / `@gluon.jit` decorator",
                        func.name
                    ),
                    excerpt: excerpt_of(orig),
                });
            }
        }
    }

    // 1b. AST branch-sensitive `tl.dot` tile geometry (`IfExp` branches & unrounded dynamic dims).
    let has_tl_dot = module
        .jit_funcs
        .values()
        .any(|f| stmts_call_tl_attr(&f.body, "dot"));
    if has_tl_dot {
        for func in module.funcs.values().chain(module.methods.values()) {
            scan_stmts_for_dot_tile_assigns(
                &func.body,
                &module.global_consts,
                raw_lines,
                diags,
                dedup,
            );
        }
    }

    // 1c. Scalar float hyperparameter invoking `.to(...)` instead of `tl.cast(...)` inside `@triton.jit`.
    for kfn in module.jit_funcs.values() {
        let scalar_params = collect_scalar_float_params(kfn);
        if !scalar_params.is_empty() {
            scan_stmts_for_scalar_dot_to(
                &kfn.body,
                &kfn.name,
                &scalar_params,
                raw_lines,
                diags,
                dedup,
            );
        }
        // 1d. `@triton.jit` early `return` followed by top-level `: tl.constexpr` declaration
        check_early_return_before_constexpr(kfn, raw_lines, diags, dedup);
    }
    for fn_cand in module.funcs.values() {
        if find_first_device_tl_call(&fn_cand.body).is_some() {
            check_early_return_before_constexpr(fn_cand, raw_lines, diags, dedup);
        }
    }
}

fn check_host_partial_2d_stride_launch(
    stmts: &[PyStmt],
    fn_name: &str,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    let mut contig_tensors: BTreeSet<String> = BTreeSet::new();
    collect_contiguous_normalized_vars(stmts, &mut contig_tensors);
    scan_launches_for_missing_col_stride(stmts, fn_name, &contig_tensors, raw_lines, diags, dedup);
}

fn collect_contiguous_normalized_vars(stmts: &[PyStmt], out: &mut BTreeSet<String>) {
    for st in stmts {
        match st {
            PyStmt::Assign {
                target: AssignTarget::Name(nm),
                value,
                ..
            } => {
                if expr_contains_call_name(value, "contiguous")
                    || expr_contains_call_name(value, "empty")
                    || expr_contains_call_name(value, "zeros")
                    || expr_contains_call_name(value, "ones")
                {
                    out.insert(nm.clone());
                }
            }
            PyStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_contiguous_normalized_vars(then_body, out);
                collect_contiguous_normalized_vars(else_body, out);
            }
            PyStmt::For { body, .. } | PyStmt::While { body, .. } => {
                collect_contiguous_normalized_vars(body, out);
            }
            _ => {}
        }
    }
}

fn scan_launches_for_missing_col_stride(
    stmts: &[PyStmt],
    fn_name: &str,
    contig_tensors: &BTreeSet<String>,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    for st in stmts {
        match st {
            PyStmt::Expr { line, expr }
            | PyStmt::Assign {
                line, value: expr, ..
            } => {
                check_launch_expr_partial_stride(
                    expr,
                    *line,
                    fn_name,
                    contig_tensors,
                    raw_lines,
                    diags,
                    dedup,
                );
            }
            PyStmt::If {
                then_body,
                else_body,
                ..
            } => {
                scan_launches_for_missing_col_stride(
                    then_body,
                    fn_name,
                    contig_tensors,
                    raw_lines,
                    diags,
                    dedup,
                );
                scan_launches_for_missing_col_stride(
                    else_body,
                    fn_name,
                    contig_tensors,
                    raw_lines,
                    diags,
                    dedup,
                );
            }
            PyStmt::For { body, .. } | PyStmt::While { body, .. } => {
                scan_launches_for_missing_col_stride(
                    body,
                    fn_name,
                    contig_tensors,
                    raw_lines,
                    diags,
                    dedup,
                );
            }
            _ => {}
        }
    }
}

fn check_launch_expr_partial_stride(
    expr: &PyExpr,
    line: usize,
    fn_name: &str,
    contig_tensors: &BTreeSet<String>,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    let PyExpr::Call {
        func, args, kwargs, ..
    } = expr
    else {
        return;
    };
    let is_grid_launch = matches!(func.as_ref(), PyExpr::Subscript { .. });
    if is_grid_launch {
        let mut stride_axes_by_tensor: BTreeMap<String, BTreeSet<i64>> = BTreeMap::new();
        for a in args.iter().chain(kwargs.iter().map(|(_, v)| v)) {
            collect_tensor_stride_calls(a, &mut stride_axes_by_tensor);
        }
        for (tnm, axes) in stride_axes_by_tensor {
            if contig_tensors.contains(&tnm) {
                continue;
            }
            let has_outer = axes.contains(&0) || axes.contains(&-2);
            let has_inner = axes.contains(&1) || axes.contains(&-1) || axes.len() >= 2;
            let low = tnm.to_ascii_lowercase();
            let likely_transposable = low.contains("grad")
                || low.contains("weight")
                || low.contains("mat")
                || low == "k"
                || low == "v";
            if has_outer
                && !has_inner
                && likely_transposable
                && dedup.insert(("KP49".into(), line, format!("col_stride:{fn_name}:{tnm}")))
            {
                let orig = raw_lines.get(line.saturating_sub(1)).copied().unwrap_or("");
                diags.push(LintDiagnostic {
                    rule_id: "KP49".into(),
                    severity: Severity::Warning,
                    line,
                    message: format!(
                        "host-launch-missing-inner-stride: kernel launch in '{fn_name}' passes `{tnm}.stride(0)` without `{tnm}.stride(-1)` or `{tnm}.contiguous()`, silently corrupting transposed gradient/weight views"
                    ),
                    excerpt: excerpt_of(orig),
                });
            }
        }
    }
    for a in args {
        check_launch_expr_partial_stride(a, line, fn_name, contig_tensors, raw_lines, diags, dedup);
    }
}

fn collect_tensor_stride_calls(expr: &PyExpr, out: &mut BTreeMap<String, BTreeSet<i64>>) {
    match expr {
        PyExpr::Call { func, args, .. } => {
            if let PyExpr::Attr { base, attr } = func.as_ref() {
                if attr == "stride" && args.len() == 1 {
                    if let PyExpr::Name(tnm) = base.as_ref() {
                        let ax_opt = match &args[0] {
                            PyExpr::Int(v) => Some(*v),
                            PyExpr::Unary {
                                op: super::py_ast::UnaryOp::Neg,
                                expr: sub,
                            } => match sub.as_ref() {
                                PyExpr::Int(v) => Some(-*v),
                                _ => None,
                            },
                            _ => None,
                        };
                        if let Some(ax) = ax_opt {
                            out.entry(tnm.clone()).or_default().insert(ax);
                        }
                    }
                }
            }
            for a in args {
                collect_tensor_stride_calls(a, out);
            }
        }
        PyExpr::BinOp { left, right, .. } => {
            collect_tensor_stride_calls(left, out);
            collect_tensor_stride_calls(right, out);
        }
        _ => {}
    }
}

fn check_early_return_before_constexpr(
    kfn: &PyFunc,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    let mut saw_early_return_line: Option<usize> = None;
    for st in &kfn.body {
        if saw_early_return_line.is_none() {
            if let PyStmt::If {
                line,
                then_body,
                else_body,
                ..
            } = st
            {
                if then_body.iter().any(|s| matches!(s, PyStmt::Return { .. }))
                    || else_body.iter().any(|s| matches!(s, PyStmt::Return { .. }))
                {
                    saw_early_return_line = Some(*line);
                }
            }
        } else if let Some(ret_ln) = saw_early_return_line {
            let st_line = stmt_max_line_local(st);
            let raw = raw_lines
                .get(st_line.saturating_sub(1))
                .copied()
                .unwrap_or("");
            let no_cmt = raw.split('#').next().unwrap_or(raw);
            if no_cmt.contains("constexpr")
                && dedup.insert(("KP49".into(), ret_ln, format!("early_ret_ce:{}", kfn.name)))
            {
                let ret_orig = raw_lines
                    .get(ret_ln.saturating_sub(1))
                    .copied()
                    .unwrap_or("");
                diags.push(LintDiagnostic {
                    rule_id: "KP49".into(),
                    severity: Severity::Warning,
                    line: ret_ln,
                    message: format!(
                        "triton-early-return-before-constexpr: early `return` in '{}' precedes `tl.constexpr` binding at line {st_line}, failing Triton/Gluon SSA lowering; guard body under `if cond:` instead",
                        kfn.name
                    ),
                    excerpt: excerpt_of(ret_orig),
                });
                break;
            }
        }
    }
}

fn is_functionally_jit_wrapped(source: &str, fn_name: &str) -> bool {
    let pat1 = format!("jit({fn_name}");
    let pat2 = format!("({fn_name})");
    source.contains(&pat1)
        || (source.contains(&pat2)
            && (source.contains("triton.jit") || source.contains("autotune")))
}

fn find_first_device_tl_call(stmts: &[PyStmt]) -> Option<(usize, &'static str)> {
    for st in stmts {
        match st {
            PyStmt::Assign { line, value, .. }
            | PyStmt::AugAssign { line, value, .. }
            | PyStmt::Expr { line, expr: value }
            | PyStmt::Assert {
                line, test: value, ..
            } => {
                if let Some(p) = expr_device_tl_call(value) {
                    return Some((*line, p));
                }
            }
            PyStmt::Return {
                line,
                value: Some(v),
            } => {
                if let Some(p) = expr_device_tl_call(v) {
                    return Some((*line, p));
                }
            }
            PyStmt::If {
                line,
                cond,
                then_body,
                else_body,
            } => {
                if let Some(p) = expr_device_tl_call(cond) {
                    return Some((*line, p));
                }
                if let Some(hit) = find_first_device_tl_call(then_body)
                    .or_else(|| find_first_device_tl_call(else_body))
                {
                    return Some(hit);
                }
            }
            PyStmt::For {
                line, iter, body, ..
            } => {
                if let Some(p) = expr_device_tl_call(iter) {
                    return Some((*line, p));
                }
                if let Some(hit) = find_first_device_tl_call(body) {
                    return Some(hit);
                }
            }
            PyStmt::While { line, cond, body } => {
                if let Some(p) = expr_device_tl_call(cond) {
                    return Some((*line, p));
                }
                if let Some(hit) = find_first_device_tl_call(body) {
                    return Some(hit);
                }
            }
            _ => {}
        }
    }
    None
}

fn expr_device_tl_call(expr: &PyExpr) -> Option<&'static str> {
    match expr {
        PyExpr::Call {
            func, args, kwargs, ..
        } => {
            if let PyExpr::Attr { base, attr } = func.as_ref() {
                if let PyExpr::Name(m) = base.as_ref() {
                    if m == "tl" {
                        for &cand in DEVICE_ONLY_TL_CALLS {
                            if attr == cand {
                                return Some(cand);
                            }
                        }
                    }
                }
                if let Some(hit) = expr_device_tl_call(base) {
                    return Some(hit);
                }
            }
            for a in args {
                if let Some(hit) = expr_device_tl_call(a) {
                    return Some(hit);
                }
            }
            for (_, v) in kwargs {
                if let Some(hit) = expr_device_tl_call(v) {
                    return Some(hit);
                }
            }
            None
        }
        PyExpr::BinOp { left, right, .. } => {
            expr_device_tl_call(left).or_else(|| expr_device_tl_call(right))
        }
        PyExpr::Unary { expr: sub, .. } | PyExpr::Attr { base: sub, .. } => {
            expr_device_tl_call(sub)
        }
        PyExpr::Subscript { base, index } => {
            expr_device_tl_call(base).or_else(|| expr_device_tl_call(index))
        }
        PyExpr::IfExp {
            cond,
            then_expr,
            else_expr,
        } => expr_device_tl_call(cond)
            .or_else(|| expr_device_tl_call(then_expr))
            .or_else(|| expr_device_tl_call(else_expr)),
        PyExpr::Tuple(elts) => elts.iter().find_map(expr_device_tl_call),
        _ => None,
    }
}

fn stmts_call_tl_attr(stmts: &[PyStmt], target_attr: &str) -> bool {
    stmts.iter().any(|st| match st {
        PyStmt::Assign { value, .. }
        | PyStmt::AugAssign { value, .. }
        | PyStmt::Expr { expr: value, .. } => expr_calls_tl_attr(value, target_attr),
        PyStmt::Return { value: Some(v), .. } => expr_calls_tl_attr(v, target_attr),
        PyStmt::If {
            cond,
            then_body,
            else_body,
            ..
        } => {
            expr_calls_tl_attr(cond, target_attr)
                || stmts_call_tl_attr(then_body, target_attr)
                || stmts_call_tl_attr(else_body, target_attr)
        }
        PyStmt::For { body, .. } | PyStmt::While { body, .. } => {
            stmts_call_tl_attr(body, target_attr)
        }
        _ => false,
    })
}

fn expr_calls_tl_attr(expr: &PyExpr, target_attr: &str) -> bool {
    match expr {
        PyExpr::Call {
            func, args, kwargs, ..
        } => {
            if let PyExpr::Attr { base, attr } = func.as_ref() {
                if attr == target_attr && matches!(base.as_ref(), PyExpr::Name(m) if m == "tl") {
                    return true;
                }
                if expr_calls_tl_attr(base, target_attr) {
                    return true;
                }
            }
            args.iter().any(|a| expr_calls_tl_attr(a, target_attr))
                || kwargs
                    .iter()
                    .any(|(_, v)| expr_calls_tl_attr(v, target_attr))
        }
        PyExpr::BinOp { left, right, .. } => {
            expr_calls_tl_attr(left, target_attr) || expr_calls_tl_attr(right, target_attr)
        }
        PyExpr::Unary { expr: sub, .. } | PyExpr::Attr { base: sub, .. } => {
            expr_calls_tl_attr(sub, target_attr)
        }
        PyExpr::IfExp {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_calls_tl_attr(cond, target_attr)
                || expr_calls_tl_attr(then_expr, target_attr)
                || expr_calls_tl_attr(else_expr, target_attr)
        }
        PyExpr::Tuple(elts) => elts.iter().any(|e| expr_calls_tl_attr(e, target_attr)),
        _ => false,
    }
}

fn is_dot_tile_var(nm: &str) -> bool {
    matches!(
        nm,
        "BK" | "BV" | "BM" | "BN" | "BLOCK_K" | "BLOCK_V" | "BLOCK_M" | "BLOCK_N" | "BLOCK_DMODEL"
    )
}

fn scan_stmts_for_dot_tile_assigns(
    stmts: &[PyStmt],
    consts: &BTreeMap<String, i64>,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    for st in stmts {
        match st {
            PyStmt::Assign {
                line,
                target,
                value,
            } => match target {
                AssignTarget::Name(nm) if is_dot_tile_var(nm) => {
                    audit_dot_tile_expr(nm, value, *line, consts, raw_lines, diags, dedup);
                }
                AssignTarget::Tuple(names) => {
                    if let PyExpr::Tuple(vals) = value {
                        for (nm, ve) in names.iter().zip(vals.iter()) {
                            if is_dot_tile_var(nm) {
                                audit_dot_tile_expr(nm, ve, *line, consts, raw_lines, diags, dedup);
                            }
                        }
                    }
                }
                _ => {}
            },
            PyStmt::If {
                then_body,
                else_body,
                ..
            } => {
                scan_stmts_for_dot_tile_assigns(then_body, consts, raw_lines, diags, dedup);
                scan_stmts_for_dot_tile_assigns(else_body, consts, raw_lines, diags, dedup);
            }
            PyStmt::For { body, .. } | PyStmt::While { body, .. } => {
                scan_stmts_for_dot_tile_assigns(body, consts, raw_lines, diags, dedup);
            }
            _ => {}
        }
    }
}

fn audit_dot_tile_expr(
    tile_var: &str,
    expr: &PyExpr,
    line: usize,
    consts: &BTreeMap<String, i64>,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    if let PyExpr::IfExp {
        then_expr,
        else_expr,
        ..
    } = expr
    {
        audit_dot_tile_expr(tile_var, then_expr, line, consts, raw_lines, diags, dedup);
        audit_dot_tile_expr(tile_var, else_expr, line, consts, raw_lines, diags, dedup);
        return;
    }
    let PyExpr::Call { func, args, .. } = expr else {
        return;
    };
    let is_min = matches!(func.as_ref(), PyExpr::Name(n) if n == "min");
    if !is_min || args.len() != 2 {
        return;
    }
    let has_npow2 = expr_contains_call_name(expr, "next_power_of_2");
    let has_max16 = expr_has_floor_at_least_16(expr, consts);
    let orig = raw_lines.get(line.saturating_sub(1)).copied().unwrap_or("");
    if has_npow2 && !has_max16 {
        if dedup.insert(("KP49".into(), line, format!("sub16:{tile_var}"))) {
            diags.push(LintDiagnostic {
                rule_id: "KP49".into(),
                severity: Severity::Warning,
                line,
                message: format!(
                    "triton-dot-branch-sub16-tile: `{tile_var}` branch clamps `min(..., next_power_of_2(dim))` without `max(..., 16)` floor; `dim < 16` crashes `tl.dot`"
                ),
                excerpt: excerpt_of(orig),
            });
        }
    } else if !has_npow2 {
        // `BK = min(K, 32)` where `K` is an unrounded dynamic dimension name (`K`, `V`, `D`, `head_dim`)
        let has_dyn_dim = args.iter().any(|a| {
            matches!(
                a,
                PyExpr::Name(d)
                    if !consts.contains_key(d)
                        && matches!(d.as_str(), "K" | "V" | "D" | "N" | "M" | "head_dim" | "d_head")
            )
        });
        let has_const_cap = args
            .iter()
            .any(|a| matches!(a, PyExpr::Int(c) if (16..=256).contains(c)));
        if has_dyn_dim
            && has_const_cap
            && dedup.insert(("KP49".into(), line, format!("nonpow2:{tile_var}")))
        {
            diags.push(LintDiagnostic {
                rule_id: "KP49".into(),
                severity: Severity::Warning,
                line,
                message: format!(
                    "triton-dot-unrounded-tile-dim: `{tile_var} = min(dim, ...)` passes unrounded dynamic dimension into `tl.dot` tile without `triton.next_power_of_2(dim)`"
                ),
                excerpt: excerpt_of(orig),
            });
        }
    }
}

fn expr_contains_call_name(expr: &PyExpr, want: &str) -> bool {
    match expr {
        PyExpr::Call {
            func, args, kwargs, ..
        } => {
            let direct = match func.as_ref() {
                PyExpr::Name(n) => n == want,
                PyExpr::Attr { attr, .. } => attr == want,
                _ => false,
            };
            direct
                || args.iter().any(|a| expr_contains_call_name(a, want))
                || kwargs.iter().any(|(_, v)| expr_contains_call_name(v, want))
        }
        PyExpr::BinOp { left, right, .. } => {
            expr_contains_call_name(left, want) || expr_contains_call_name(right, want)
        }
        PyExpr::IfExp {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_contains_call_name(cond, want)
                || expr_contains_call_name(then_expr, want)
                || expr_contains_call_name(else_expr, want)
        }
        _ => false,
    }
}

fn expr_has_floor_at_least_16(expr: &PyExpr, consts: &BTreeMap<String, i64>) -> bool {
    match expr {
        PyExpr::Call { func, args, .. } => {
            if matches!(func.as_ref(), PyExpr::Name(n) if n == "max")
                && args.iter().any(|a| match a {
                    PyExpr::Int(v) => *v >= 16,
                    PyExpr::Name(nm) => consts.get(nm).copied().unwrap_or(0) >= 16,
                    _ => false,
                })
            {
                return true;
            }
            args.iter().any(|a| expr_has_floor_at_least_16(a, consts))
        }
        _ => false,
    }
}

fn collect_scalar_float_params(kfn: &PyFunc) -> BTreeSet<String> {
    let mut ptr_used = BTreeSet::new();
    collect_ptr_like_vars_in_stmts(&kfn.body, &mut ptr_used);
    let mut out = BTreeSet::new();
    for (i, p) in kfn.params.iter().enumerate() {
        if kfn.constexpr_params.contains(p)
            || kfn.tensor_params.contains(p)
            || ptr_used.contains(p)
            || p.contains("ptr")
            || p.contains("stride")
        {
            continue;
        }
        let has_float_default = matches!(kfn.defaults.get(i), Some(Some(PyExpr::Float(_))));
        let is_canonical_scalar = matches!(
            p.as_str(),
            "eps" | "epsilon" | "softcap" | "logit_cap" | "sm_scale" | "softmax_scale"
        );
        if has_float_default || is_canonical_scalar {
            out.insert(p.clone());
        }
    }
    out
}

fn collect_ptr_like_vars_in_stmts(stmts: &[PyStmt], out: &mut BTreeSet<String>) {
    for st in stmts {
        match st {
            PyStmt::Assign { target, value, .. } => {
                if let AssignTarget::Name(nm) = target {
                    // Reassigned locally to a tensor (`eps = tl.load(...)`), no longer raw host float.
                    if expr_device_tl_call(value).is_some() {
                        out.insert(nm.clone());
                    }
                }
                collect_ptr_like_in_expr(value, out);
            }
            PyStmt::AugAssign { target, value, .. } => {
                out.insert(target.clone());
                collect_ptr_like_in_expr(value, out);
            }
            PyStmt::Expr { expr, .. } => collect_ptr_like_in_expr(expr, out),
            PyStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_ptr_like_vars_in_stmts(then_body, out);
                collect_ptr_like_vars_in_stmts(else_body, out);
            }
            PyStmt::For { body, .. } | PyStmt::While { body, .. } => {
                collect_ptr_like_vars_in_stmts(body, out);
            }
            _ => {}
        }
    }
}

fn collect_ptr_like_in_expr(expr: &PyExpr, out: &mut BTreeSet<String>) {
    match expr {
        PyExpr::Call {
            func, args, kwargs, ..
        } => {
            if let PyExpr::Attr { base, attr } = func.as_ref() {
                if matches!(base.as_ref(), PyExpr::Name(m) if m == "tl")
                    && matches!(attr.as_str(), "load" | "store" | "make_block_ptr")
                {
                    if let Some(first) = args.first() {
                        collect_names_in_expr(first, out);
                    }
                }
            }
            for a in args {
                collect_ptr_like_in_expr(a, out);
            }
            for (_, v) in kwargs {
                collect_ptr_like_in_expr(v, out);
            }
        }
        PyExpr::BinOp { left, right, .. } => {
            collect_ptr_like_in_expr(left, out);
            collect_ptr_like_in_expr(right, out);
        }
        _ => {}
    }
}

fn collect_names_in_expr(expr: &PyExpr, out: &mut BTreeSet<String>) {
    match expr {
        PyExpr::Name(n) => {
            out.insert(n.clone());
        }
        PyExpr::BinOp { left, right, .. } => {
            collect_names_in_expr(left, out);
            collect_names_in_expr(right, out);
        }
        _ => {}
    }
}

fn scan_stmts_for_scalar_dot_to(
    stmts: &[PyStmt],
    kname: &str,
    scalars: &BTreeSet<String>,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    for st in stmts {
        match st {
            PyStmt::Assign { line, value, .. }
            | PyStmt::AugAssign { line, value, .. }
            | PyStmt::Expr { line, expr: value } => {
                check_expr_scalar_dot_to(value, *line, kname, scalars, raw_lines, diags, dedup);
            }
            PyStmt::If {
                then_body,
                else_body,
                ..
            } => {
                scan_stmts_for_scalar_dot_to(then_body, kname, scalars, raw_lines, diags, dedup);
                scan_stmts_for_scalar_dot_to(else_body, kname, scalars, raw_lines, diags, dedup);
            }
            PyStmt::For { body, .. } | PyStmt::While { body, .. } => {
                scan_stmts_for_scalar_dot_to(body, kname, scalars, raw_lines, diags, dedup);
            }
            _ => {}
        }
    }
}

fn check_expr_scalar_dot_to(
    expr: &PyExpr,
    line: usize,
    kname: &str,
    scalars: &BTreeSet<String>,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    match expr {
        PyExpr::Call {
            func, args, kwargs, ..
        } => {
            if let PyExpr::Attr { base, attr } = func.as_ref() {
                if attr == "to" && args.len() == 1 {
                    if let PyExpr::Name(p) = base.as_ref() {
                        if scalars.contains(p)
                            && dedup.insert(("KP49".into(), line, format!("scalar_to:{p}")))
                        {
                            let orig = raw_lines.get(line.saturating_sub(1)).copied().unwrap_or("");
                            diags.push(LintDiagnostic {
                                rule_id: "KP49".into(),
                                severity: Severity::Warning,
                                line,
                                message: format!(
                                    "triton-scalar-param-dot-to: scalar parameter `{p}` in '{kname}' calls `{p}.to(...)` which fails under `torch.compile` when `{p}` is a Python float; use `tl.cast({p}, ...)`"
                                ),
                                excerpt: excerpt_of(orig),
                            });
                        }
                    }
                }
                check_expr_scalar_dot_to(base, line, kname, scalars, raw_lines, diags, dedup);
            }
            for a in args {
                check_expr_scalar_dot_to(a, line, kname, scalars, raw_lines, diags, dedup);
            }
            for (_, v) in kwargs {
                check_expr_scalar_dot_to(v, line, kname, scalars, raw_lines, diags, dedup);
            }
        }
        PyExpr::BinOp { left, right, .. } => {
            check_expr_scalar_dot_to(left, line, kname, scalars, raw_lines, diags, dedup);
            check_expr_scalar_dot_to(right, line, kname, scalars, raw_lines, diags, dedup);
        }
        PyExpr::Unary { expr: sub, .. } => {
            check_expr_scalar_dot_to(sub, line, kname, scalars, raw_lines, diags, dedup);
        }
        _ => {}
    }
}

// ============================================================================
// Domain 2 (`KP50`): SSA 32/64-Bit Pointer-Offset Bitwidth Abstract Lattice
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BitWidth {
    ConstSmall,
    I32Idx,
    I32Stride,
    I32OverflowProduct,
    I64Safe,
    PtrBase,
    PtrWithOverflow,
}

fn check_domain2_triton_ssa_bitwidth(
    source: &str,
    module: &PyModule,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    // 2c. Codegen template strings (`writeline` / f-string Triton kernel emitters) multiplying 32-bit index by stride
    if source.contains("writeline") && source.contains("stride") {
        let re_codegen_i32_mul =
            static_re!(r#"(?:cur_index|input_idx|indices_idx)[^"'\n*]*\*[^"'\n+]*stride"#);
        let re_codegen_unwidened_load =
            static_re!(r#"cur_index\{[^}]+\}\s*=\s*tl\.load\([^"\n]+\)"#);
        for (idx, rl) in raw_lines.iter().enumerate() {
            let no_cmt = rl.split('#').next().unwrap_or(rl);
            let lineno = idx + 1;
            if (re_codegen_i32_mul.is_match(no_cmt) || re_codegen_unwidened_load.is_match(no_cmt))
                && !no_cmt.contains("tl.int64")
                && dedup.insert(("KP50".into(), lineno, "codegen_i32_stride".into()))
            {
                diags.push(LintDiagnostic {
                    rule_id: "KP50".into(),
                    severity: Severity::Warning,
                    line: lineno,
                    message: "codegen-int32-index-stride-overflow: generated Triton expression multiplies/loads 32-bit index without `.to(tl.int64)` widening".into(),
                    excerpt: excerpt_of(rl),
                });
            }
        }
    }

    // 2d. Intra-kernel scalar index added directly next to `idx * stride_seq` without its own stride factor
    //     e.g. `tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t)` when `i_t` is a scalar step index.
    let re_partial_2d_stride = static_re!(
        r"\btl\.(?:load|store)\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\+\s*[A-Za-z_][A-Za-z0-9_]*\s*\*\s*(stride_[A-Za-z0-9_]+)\s*\+\s*(i_[A-Za-z0-9_]+|tok_idx|col_idx)\s*\)"
    );
    for (idx, rl) in raw_lines.iter().enumerate() {
        let no_cmt = rl.split('#').next().unwrap_or(rl);
        if let Some(caps) = re_partial_2d_stride.captures(no_cmt) {
            let lineno = idx + 1;
            let ptr_nm = &caps[1];
            let s_nm = &caps[2];
            let bare_idx = &caps[3];
            if dedup.insert((
                "KP43".into(),
                lineno,
                format!("partial_stride:{ptr_nm}:{bare_idx}"),
            )) {
                diags.push(LintDiagnostic {
                    rule_id: "KP43".into(),
                    severity: Severity::Warning,
                    line: lineno,
                    message: format!(
                        "kernel-partial-stride-omission: `{ptr_nm}` scales outer index by `{s_nm}` but adds inner index `{bare_idx}` with implicit unit stride `1`"
                    ),
                    excerpt: excerpt_of(rl),
                });
            }
        }
    }

    // Collect lines already flagged by legacy single-line KP27 to avoid duplicate noise.
    let kp27_lines: BTreeSet<usize> = diags
        .iter()
        .filter(|d| d.rule_id == "KP27")
        .map(|d| d.line)
        .collect();

    for kfn in module.jit_funcs.values() {
        let mut env: BTreeMap<String, BitWidth> = BTreeMap::new();
        for p in &kfn.params {
            let low = p.to_ascii_lowercase();
            let bw = if kfn.i64_params.contains(p) {
                BitWidth::I64Safe
            } else if kfn.constexpr_params.contains(p) || p.starts_with("BLOCK") {
                BitWidth::ConstSmall
            } else if low.ends_with("_ptr") || low.starts_with("ptr_") || low == "ptr" {
                BitWidth::PtrBase
            } else if low.contains("stride") {
                BitWidth::I32Stride
            } else if low.contains("idx")
                || low.contains("row")
                || low.contains("pid")
                || low.starts_with("i_")
            {
                BitWidth::I32Idx
            } else {
                BitWidth::ConstSmall
            };
            env.insert(p.clone(), bw);
        }
        let mut emitted_in_fn = 0usize;
        eval_stmts_bitwidth(
            &kfn.body,
            &kfn.name,
            &mut env,
            &kp27_lines,
            raw_lines,
            &mut emitted_in_fn,
            diags,
            dedup,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_stmts_bitwidth(
    stmts: &[PyStmt],
    kname: &str,
    env: &mut BTreeMap<String, BitWidth>,
    kp27_lines: &BTreeSet<usize>,
    raw_lines: &[&str],
    emitted_in_fn: &mut usize,
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    for st in stmts {
        if *emitted_in_fn >= 32 {
            return;
        }
        match st {
            PyStmt::Assign {
                line,
                target,
                value,
            } => {
                let mut witness: Option<String> = None;
                let bw = eval_expr_bitwidth(value, env, &mut witness);
                if (witness.is_some()
                    || matches!(bw, BitWidth::I32OverflowProduct | BitWidth::PtrWithOverflow))
                    && !kp27_lines.contains(line)
                {
                    if let Some(w) = &witness {
                        emit_kp50_triton(*line, kname, w, raw_lines, emitted_in_fn, diags, dedup);
                    }
                }
                if let AssignTarget::Name(nm) = target {
                    // Heuristic: loaded slot/page/token index from an index pointer starts as 32-bit unless cast;
                    // locally computed `*stride*` variable stays 32-bit `I32Stride` unless widened to 64-bit!
                    let low_nm = nm.to_ascii_lowercase();
                    let final_bw = if bw == BitWidth::ConstSmall
                        && is_index_load_expr(value)
                        && is_index_var_name(nm)
                    {
                        BitWidth::I32Idx
                    } else if bw != BitWidth::I64Safe
                        && bw != BitWidth::I32OverflowProduct
                        && low_nm.contains("stride")
                    {
                        BitWidth::I32Stride
                    } else {
                        bw
                    };
                    env.insert(nm.clone(), final_bw);
                }
            }
            PyStmt::AugAssign {
                line,
                target,
                op,
                value,
            } => {
                let mut witness: Option<String> = None;
                let rhs_bw = eval_expr_bitwidth(value, env, &mut witness);
                let lhs_bw = env.get(target).copied().unwrap_or(BitWidth::ConstSmall);
                let combined = combine_binop_bw(*op, lhs_bw, rhs_bw);
                if (witness.is_some()
                    || matches!(
                        combined,
                        BitWidth::I32OverflowProduct | BitWidth::PtrWithOverflow
                    ))
                    && !kp27_lines.contains(line)
                {
                    let desc = witness.unwrap_or_else(|| target.clone());
                    emit_kp50_triton(*line, kname, &desc, raw_lines, emitted_in_fn, diags, dedup);
                }
                env.insert(target.clone(), combined);
            }
            PyStmt::Expr { line, expr } => {
                let mut witness: Option<String> = None;
                let _ = eval_expr_bitwidth(expr, env, &mut witness);
                if !kp27_lines.contains(line) {
                    if let Some(w) = witness {
                        emit_kp50_triton(*line, kname, &w, raw_lines, emitted_in_fn, diags, dedup);
                    }
                }
            }
            PyStmt::If {
                then_body,
                else_body,
                ..
            } => {
                let mut env_then = env.clone();
                let mut env_else = env.clone();
                eval_stmts_bitwidth(
                    then_body,
                    kname,
                    &mut env_then,
                    kp27_lines,
                    raw_lines,
                    emitted_in_fn,
                    diags,
                    dedup,
                );
                eval_stmts_bitwidth(
                    else_body,
                    kname,
                    &mut env_else,
                    kp27_lines,
                    raw_lines,
                    emitted_in_fn,
                    diags,
                    dedup,
                );
                for (k, vt) in env_then {
                    if env_else.get(&k) == Some(&vt) {
                        env.insert(k, vt);
                    }
                }
            }
            PyStmt::For { var, body, .. } => {
                env.entry(var.clone()).or_insert(BitWidth::I32Idx);
                eval_stmts_bitwidth(
                    body,
                    kname,
                    env,
                    kp27_lines,
                    raw_lines,
                    emitted_in_fn,
                    diags,
                    dedup,
                );
            }
            PyStmt::While { body, .. } => {
                eval_stmts_bitwidth(
                    body,
                    kname,
                    env,
                    kp27_lines,
                    raw_lines,
                    emitted_in_fn,
                    diags,
                    dedup,
                );
            }
            _ => {}
        }
    }
}

fn emit_kp50_triton(
    line: usize,
    kname: &str,
    witness: &str,
    raw_lines: &[&str],
    emitted_in_fn: &mut usize,
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    if dedup.insert(("KP50".into(), line, format!("ssa_i32:{kname}:{witness}"))) {
        let orig = raw_lines.get(line.saturating_sub(1)).copied().unwrap_or("");
        diags.push(LintDiagnostic {
            rule_id: "KP50".into(),
            severity: Severity::Warning,
            line,
            message: format!(
                "ssa-int32-pointer-offset-overflow: 32-bit SSA index*stride product `{witness}` in '{kname}' wraps past 2^31 elements (survives `[:, None]` broadcast); promote index or stride via `.to(tl.int64)` before multiplication"
            ),
            excerpt: excerpt_of(orig),
        });
        *emitted_in_fn += 1;
    }
}

fn is_index_load_expr(expr: &PyExpr) -> bool {
    match expr {
        PyExpr::Call { func, .. } => {
            if let PyExpr::Attr { base, attr } = func.as_ref() {
                attr == "load" && matches!(base.as_ref(), PyExpr::Name(m) if m == "tl")
            } else {
                false
            }
        }
        _ => false,
    }
}

fn is_index_var_name(nm: &str) -> bool {
    let low = nm.to_ascii_lowercase();
    low.contains("slot")
        || low.contains("idx")
        || low.contains("page")
        || low.contains("block")
        || low.contains("row")
        || low.contains("tok")
        || low.contains("ind")
        || low.starts_with("i_")
}

fn eval_expr_bitwidth(
    expr: &PyExpr,
    env: &BTreeMap<String, BitWidth>,
    witness: &mut Option<String>,
) -> BitWidth {
    match expr {
        PyExpr::Int(_) | PyExpr::Bool(_) | PyExpr::Float(_) | PyExpr::Str(_) | PyExpr::NoneLit => {
            BitWidth::ConstSmall
        }
        PyExpr::Name(nm) => env.get(nm).copied().unwrap_or_else(|| {
            let low = nm.to_ascii_lowercase();
            if low.contains("stride") {
                BitWidth::I32Stride
            } else {
                BitWidth::ConstSmall
            }
        }),
        PyExpr::Subscript { base, .. } => {
            // `offs_am[:, None]` or `slot[:, None]` preserves exact element bitwidth!
            eval_expr_bitwidth(base, env, witness)
        }
        PyExpr::Call {
            func, args, kwargs, ..
        } => {
            if let PyExpr::Attr { base, attr } = func.as_ref() {
                // `x.to(tl.int64)` or `x.to(tl.uint64)`
                if attr == "to" && args.len() == 1 {
                    let mut inner_w = None;
                    let base_bw = eval_expr_bitwidth(base, env, &mut inner_w);
                    if expr_mentions_i64(&args[0]) {
                        // Crucial: `(i32_idx * i32_stride).to(tl.int64)` cast AFTER multiplication already overflowed!
                        if base_bw == BitWidth::I32OverflowProduct {
                            if witness.is_none() {
                                *witness = inner_w;
                            }
                            return BitWidth::I32OverflowProduct;
                        }
                        return BitWidth::I64Safe;
                    }
                    if expr_mentions_i32(&args[0]) {
                        return BitWidth::I32Idx;
                    }
                    return base_bw;
                }
                if matches!(base.as_ref(), PyExpr::Name(m) if m == "tl") {
                    match attr.as_str() {
                        "program_id" | "arange" => return BitWidth::I32Idx,
                        "cast" if args.len() >= 2 => {
                            let mut inner_w = None;
                            let b0 = eval_expr_bitwidth(&args[0], env, &mut inner_w);
                            if expr_mentions_i64(&args[1]) {
                                if b0 == BitWidth::I32OverflowProduct {
                                    if witness.is_none() {
                                        *witness = inner_w;
                                    }
                                    return BitWidth::I32OverflowProduct;
                                }
                                return BitWidth::I64Safe;
                            }
                            return b0;
                        }
                        "expand_dims" | "reshape" | "view" | "broadcast_to" if !args.is_empty() => {
                            return eval_expr_bitwidth(&args[0], env, witness);
                        }
                        "load" | "store" | "make_block_ptr" | "atomic_add" | "atomic_max"
                        | "atomic_min" => {
                            for a in args {
                                let _ = eval_expr_bitwidth(a, env, witness);
                            }
                            for (_, v) in kwargs {
                                let _ = eval_expr_bitwidth(v, env, witness);
                            }
                            return BitWidth::ConstSmall;
                        }
                        _ => {}
                    }
                }
            }
            for a in args {
                let _ = eval_expr_bitwidth(a, env, witness);
            }
            for (_, v) in kwargs {
                let _ = eval_expr_bitwidth(v, env, witness);
            }
            BitWidth::ConstSmall
        }
        PyExpr::BinOp { op, left, right } => {
            let lb = eval_expr_bitwidth(left, env, witness);
            let rb = eval_expr_bitwidth(right, env, witness);
            let res = combine_binop_bw(*op, lb, rb);
            if res == BitWidth::I32OverflowProduct && witness.is_none() {
                *witness = Some(format!(
                    "{} * {}",
                    short_expr_label(left),
                    short_expr_label(right)
                ));
            }
            res
        }
        PyExpr::Unary { expr: sub, .. } => eval_expr_bitwidth(sub, env, witness),
        PyExpr::IfExp {
            then_expr,
            else_expr,
            ..
        } => {
            let tb = eval_expr_bitwidth(then_expr, env, witness);
            let eb = eval_expr_bitwidth(else_expr, env, witness);
            if tb == BitWidth::I32OverflowProduct || eb == BitWidth::I32OverflowProduct {
                BitWidth::I32OverflowProduct
            } else if tb == BitWidth::I64Safe && eb == BitWidth::I64Safe {
                BitWidth::I64Safe
            } else if tb == BitWidth::I32Idx || eb == BitWidth::I32Idx {
                BitWidth::I32Idx
            } else {
                BitWidth::ConstSmall
            }
        }
        _ => BitWidth::ConstSmall,
    }
}

fn combine_binop_bw(op: BinOp, l: BitWidth, r: BitWidth) -> BitWidth {
    if matches!(
        op,
        BinOp::Eq | BinOp::NotEq | BinOp::Lt | BinOp::LtE | BinOp::Gt | BinOp::GtE
    ) {
        return BitWidth::ConstSmall;
    }
    if op == BinOp::Mul {
        if l == BitWidth::I64Safe || r == BitWidth::I64Safe {
            if l == BitWidth::I32OverflowProduct || r == BitWidth::I32OverflowProduct {
                return BitWidth::I32OverflowProduct;
            }
            return BitWidth::I64Safe;
        }
        if l == BitWidth::I32OverflowProduct || r == BitWidth::I32OverflowProduct {
            return BitWidth::I32OverflowProduct;
        }
        if (l == BitWidth::I32Idx && r == BitWidth::I32Stride)
            || (l == BitWidth::I32Stride && r == BitWidth::I32Idx)
        {
            return BitWidth::I32OverflowProduct;
        }
        if l == BitWidth::I32Idx || r == BitWidth::I32Idx {
            return BitWidth::I32Idx;
        }
        if l == BitWidth::I32Stride || r == BitWidth::I32Stride {
            return BitWidth::I32Stride;
        }
        return BitWidth::ConstSmall;
    }
    if matches!(op, BinOp::Add | BinOp::Sub) {
        if l == BitWidth::PtrWithOverflow || r == BitWidth::PtrWithOverflow {
            return BitWidth::PtrWithOverflow;
        }
        if (l == BitWidth::PtrBase && r == BitWidth::I32OverflowProduct)
            || (r == BitWidth::PtrBase && l == BitWidth::I32OverflowProduct)
        {
            return BitWidth::PtrWithOverflow;
        }
        if l == BitWidth::I32OverflowProduct || r == BitWidth::I32OverflowProduct {
            return BitWidth::I32OverflowProduct;
        }
        if l == BitWidth::PtrBase || r == BitWidth::PtrBase {
            return BitWidth::PtrBase;
        }
        if l == BitWidth::I64Safe || r == BitWidth::I64Safe {
            return BitWidth::I64Safe;
        }
        if l == BitWidth::I32Idx || r == BitWidth::I32Idx {
            return BitWidth::I32Idx;
        }
    }
    if matches!(op, BinOp::FloorDiv | BinOp::Mod | BinOp::Shl | BinOp::Shr) {
        if l == BitWidth::I64Safe {
            return BitWidth::I64Safe;
        }
        if l == BitWidth::I32Idx {
            return BitWidth::I32Idx;
        }
    }
    BitWidth::ConstSmall
}

fn expr_mentions_i64(expr: &PyExpr) -> bool {
    match expr {
        PyExpr::Name(n) => n.contains("int64") || n.contains("uint64"),
        PyExpr::Attr { attr, .. } => attr.contains("int64") || attr.contains("uint64"),
        _ => false,
    }
}

fn expr_mentions_i32(expr: &PyExpr) -> bool {
    match expr {
        PyExpr::Name(n) => n.contains("int32") || n.contains("uint32"),
        PyExpr::Attr { attr, .. } => attr.contains("int32") || attr.contains("uint32"),
        _ => false,
    }
}

fn short_expr_label(expr: &PyExpr) -> String {
    match expr {
        PyExpr::Name(n) => n.clone(),
        PyExpr::Subscript { base, .. } => format!("{}[..]", short_expr_label(base)),
        PyExpr::Call { func, .. } => format!("{}(..)", short_expr_label(func)),
        PyExpr::Attr { base, attr } => format!("{}.{attr}", short_expr_label(base)),
        _ => "expr".into(),
    }
}

fn check_domain2_cpp_ssa_bitwidth(
    code_lines: &[(usize, String)],
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
) {
    let re_kernel_hdr = static_re!(r"\b__(?:global|device)__\b");
    let re_i32_stride_sig = static_re!(
        r"\b(?:const\s+)?(?:int|int32_t|uint32_t|unsigned)\s+([A-Za-z_][A-Za-z0-9_]*stride[A-Za-z0-9_]*)\b"
    );
    let re_i32_grid_mul_decl = static_re!(
        r"\b(?:const\s+)?(?:int|int32_t|uint32_t|unsigned)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]*\b(?:blockIdx|gridDim)\.[xyz]\s*\*\s*[A-Za-z_][A-Za-z0-9_]*[^;]*);"
    );
    let re_ternary_i32_bid =
        static_re!(r"\?\s*0\s*:\s*(\d+)\s*\*\s*(bid[A-Za-z0-9_]*|blockIdx\.[xyz])\b");
    let re_i64_guard = static_re!(
        r"\b(?:int64_t|uint64_t|size_t|ptrdiff_t|index_t|long|intptr_t)\b|\b\d+(?:LL|ULL|ll|ull)\b"
    );

    let kp44_lines: BTreeSet<usize> = diags
        .iter()
        .filter(|d| d.rule_id == "KP44")
        .map(|d| d.line)
        .collect();

    let mut idx = 0usize;
    while idx < code_lines.len() {
        let (ln, code) = &code_lines[idx];
        if re_kernel_hdr.is_match(code) {
            // Collect multi-line signature up to opening `{` or `;`
            let mut sig_end = idx;
            while sig_end < code_lines.len() && sig_end < idx + 25 {
                let c = &code_lines[sig_end].1;
                for caps in re_i32_stride_sig.captures_iter(c) {
                    let sname = &caps[1];
                    let sln = code_lines[sig_end].0;
                    if !kp44_lines.contains(&sln) {
                        let orig = raw_lines.get(sln.saturating_sub(1)).copied().unwrap_or(c);
                        diags.push(LintDiagnostic {
                            rule_id: "KP50".into(),
                            severity: Severity::Warning,
                            line: sln,
                            message: format!(
                                "cpp-int32-stride-parameter: device/global signature declares 32-bit stride `{sname}`; long-context tensors (>2^31 elements) truncate or overflow before 64-bit pointer addition — declare `int64_t` / `size_t` / `ptrdiff_t`"
                            ),
                            excerpt: excerpt_of(orig),
                        });
                    }
                }
                if c.contains('{') || c.contains(';') {
                    break;
                }
                sig_end += 1;
            }
        }

        if !kp44_lines.contains(ln) {
            if let Some(caps) = re_ternary_i32_bid.captures(code) {
                let cnum = &caps[1];
                let bvar = &caps[2];
                let orig = raw_lines.get(ln.saturating_sub(1)).copied().unwrap_or(code);
                diags.push(LintDiagnostic {
                    rule_id: "KP50".into(),
                    severity: Severity::Warning,
                    line: *ln,
                    message: format!(
                        "cpp-ternary-int32-batch-offset: ternary branch `{cnum} * {bvar}` evaluates in 32-bit `int` before outer stride multiplication; use `{cnum}LL * {bvar}` or `static_cast<int64_t>`"
                    ),
                    excerpt: excerpt_of(orig),
                });
            } else if let Some(caps) = re_i32_grid_mul_decl.captures(code) {
                let vname = &caps[1];
                let rhs = &caps[2];
                if !re_i64_guard.is_match(rhs)
                    && (vname.contains("offset")
                        || vname.contains("start")
                        || vname.contains("base")
                        || vname.contains("idx"))
                {
                    let orig = raw_lines.get(ln.saturating_sub(1)).copied().unwrap_or(code);
                    diags.push(LintDiagnostic {
                        rule_id: "KP50".into(),
                        severity: Severity::Warning,
                        line: *ln,
                        message: format!(
                            "cpp-int32-tile-offset-decl: `{vname}` stores `blockIdx * tile` in narrow 32-bit integer (`{rhs}`); use `auto` / `int64_t` / `size_t` to preserve 64-bit index width"
                        ),
                        excerpt: excerpt_of(orig),
                    });
                }
            }
        }
        idx += 1;
    }
}

// ============================================================================
// Domain 3 (`KP51`): LDS/SMEM Capacity, Cross-Wave Barrier CFG & Host Stream
// ============================================================================

fn check_domain3_triton_lds_and_barriers(
    module: &PyModule,
    raw_lines: &[&str],
    policy: &PreflightPolicy,
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    let backend = policy
        .target_backend
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();
    let lds_limit_bytes: i64 = if backend.contains("rocm")
        || backend.contains("hip")
        || backend.contains("amd")
        || backend.contains("gfx")
        || backend.contains("maca")
        || backend.contains("metax")
        || backend.contains("xcore")
        || policy.target_warp_size == Some(64)
    {
        65_536 // 64 KiB physical LDS ceiling on AMD CDNA/RDNA and MetaX XCORE
    } else {
        232_448 // 227 KiB SM90 max shared memory per CTA
    };

    // Precompute inter-procedural write summary for helper `@triton.jit` functions:
    // maps `callee_name -> set of parameter positions` written via `tl.atomic_*` or `tl.store`
    // without a trailing `tl.debug_barrier()` inside the callee.
    let jit_write_summaries = compute_jit_param_write_summaries(module);

    for kfn in module.jit_funcs.values() {
        // 3a. Autotune LDS/SMEM static lower-bound overflow check
        if !kfn.has_config_pruner
            && !kfn.autotune_configs.is_empty()
            && stmts_call_tl_attr(&kfn.body, "dot")
        {
            let low_name = kfn.name.to_ascii_lowercase();
            let elem_bytes: i64 = if low_name.contains("fp8")
                || low_name.contains("a8w8")
                || low_name.contains("int8")
                || low_name.contains("fp4")
            {
                1
            } else {
                2
            };
            for (cfg, stages) in &kfn.autotune_configs {
                let bm = cfg
                    .get("BLOCK_M")
                    .or_else(|| cfg.get("BLOCK_SIZE_M"))
                    .or_else(|| cfg.get("BM"))
                    .copied()
                    .unwrap_or(0);
                let bn = cfg
                    .get("BLOCK_N")
                    .or_else(|| cfg.get("BLOCK_SIZE_N"))
                    .or_else(|| cfg.get("BN"))
                    .copied()
                    .unwrap_or(0);
                let bk = cfg
                    .get("BLOCK_K")
                    .or_else(|| cfg.get("BLOCK_SIZE_K"))
                    .or_else(|| cfg.get("BK"))
                    .copied()
                    .unwrap_or(0);
                if bm > 0 && bn > 0 && bk > 0 {
                    let eff_stages = (*stages).max(1);
                    let smem_est = (bm * bk + bk * bn) * elem_bytes * eff_stages;
                    if smem_est > lds_limit_bytes
                        && dedup.insert(("KP51".into(), kfn.line, format!("lds:{}", kfn.name)))
                    {
                        let orig = raw_lines
                            .get(kfn.line.saturating_sub(1))
                            .copied()
                            .unwrap_or("");
                        diags.push(LintDiagnostic {
                            rule_id: "KP51".into(),
                            severity: Severity::Warning,
                            line: kfn.line,
                            message: format!(
                                "triton-autotune-lds-overflow: autotune config ({bm}x{bn}x{bk}, num_stages={eff_stages}) for '{}' requires >= {smem_est}B shared memory (> {lds_limit_bytes}B target LDS ceiling) without `prune_configs_by`",
                                kfn.name
                            ),
                            excerpt: excerpt_of(orig),
                        });
                        break;
                    }
                }
            }
        }

        // 3b. Intra- and inter-procedural global `tl.atomic_*`/`tl.store` write followed by `tl.load`
        //     on the same base pointer without an intervening `tl.debug_barrier()`.
        let mut unbarriered_atomic_ptrs: BTreeSet<String> = BTreeSet::new();
        scan_stmts_atomic_read_hazard(
            &kfn.body,
            &kfn.name,
            &jit_write_summaries,
            &mut unbarriered_atomic_ptrs,
            raw_lines,
            diags,
            dedup,
        );
    }
}

fn compute_jit_param_write_summaries(module: &PyModule) -> BTreeMap<String, BTreeSet<usize>> {
    let mut out = BTreeMap::new();
    for (name, f) in &module.jit_funcs {
        let mut written_ptrs = BTreeSet::new();
        collect_unbarriered_writes_in_callee(&f.body, &mut written_ptrs);
        if !written_ptrs.is_empty() {
            let mut idxs = BTreeSet::new();
            for (i, p) in f.params.iter().enumerate() {
                if written_ptrs.contains(p) {
                    idxs.insert(i);
                }
            }
            if !idxs.is_empty() {
                out.insert(name.clone(), idxs);
            }
        }
    }
    out
}

fn collect_unbarriered_writes_in_callee(stmts: &[PyStmt], written: &mut BTreeSet<String>) {
    for st in stmts {
        match st {
            PyStmt::Assign { value, .. }
            | PyStmt::AugAssign { value, .. }
            | PyStmt::Expr { expr: value, .. } => {
                if expr_calls_tl_attr(value, "debug_barrier") {
                    written.clear();
                    continue;
                }
                for op in [
                    "store",
                    "atomic_add",
                    "atomic_max",
                    "atomic_min",
                    "atomic_xchg",
                    "atomic_cas",
                ] {
                    collect_tl_op_base_ptrs(value, op, written);
                }
            }
            PyStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_unbarriered_writes_in_callee(then_body, written);
                collect_unbarriered_writes_in_callee(else_body, written);
            }
            PyStmt::For { body, .. } | PyStmt::While { body, .. } => {
                collect_unbarriered_writes_in_callee(body, written);
            }
            _ => {}
        }
    }
}

fn scan_stmts_atomic_read_hazard(
    stmts: &[PyStmt],
    kname: &str,
    jit_write_summaries: &BTreeMap<String, BTreeSet<usize>>,
    atomic_ptrs: &mut BTreeSet<String>,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    for st in stmts {
        match st {
            PyStmt::Assign { line, value, .. }
            | PyStmt::AugAssign { line, value, .. }
            | PyStmt::Expr { line, expr: value } => {
                if expr_calls_tl_attr(value, "debug_barrier") {
                    atomic_ptrs.clear();
                    continue;
                }
                // Check loads first against previously written base pointers
                let mut loaded = BTreeSet::new();
                collect_tl_op_base_ptrs(value, "load", &mut loaded);
                for p in loaded {
                    if atomic_ptrs.contains(&p)
                        && dedup.insert(("KP51".into(), *line, format!("atomic_raw:{kname}:{p}")))
                    {
                        let orig = raw_lines.get(line.saturating_sub(1)).copied().unwrap_or("");
                        diags.push(LintDiagnostic {
                            rule_id: "KP51".into(),
                            severity: Severity::Warning,
                            line: *line,
                            message: format!(
                                "triton-write-read-missing-barrier: `{p}` is loaded in '{kname}' after an earlier global atomic/helper write without an intervening `tl.debug_barrier()`"
                            ),
                            excerpt: excerpt_of(orig),
                        });
                    }
                }
                for op in [
                    "atomic_add",
                    "atomic_max",
                    "atomic_min",
                    "atomic_xchg",
                    "atomic_cas",
                ] {
                    collect_tl_op_base_ptrs(value, op, atomic_ptrs);
                }
                collect_helper_call_written_ptrs(value, jit_write_summaries, atomic_ptrs);
            }
            PyStmt::If {
                then_body,
                else_body,
                ..
            } => {
                scan_stmts_atomic_read_hazard(
                    then_body,
                    kname,
                    jit_write_summaries,
                    atomic_ptrs,
                    raw_lines,
                    diags,
                    dedup,
                );
                scan_stmts_atomic_read_hazard(
                    else_body,
                    kname,
                    jit_write_summaries,
                    atomic_ptrs,
                    raw_lines,
                    diags,
                    dedup,
                );
            }
            PyStmt::For { body, .. } | PyStmt::While { body, .. } => {
                scan_stmts_atomic_read_hazard(
                    body,
                    kname,
                    jit_write_summaries,
                    atomic_ptrs,
                    raw_lines,
                    diags,
                    dedup,
                );
            }
            _ => {}
        }
    }
}

fn collect_helper_call_written_ptrs(
    expr: &PyExpr,
    summaries: &BTreeMap<String, BTreeSet<usize>>,
    out: &mut BTreeSet<String>,
) {
    if let PyExpr::Call { func, args, .. } = expr {
        if let PyExpr::Name(callee) = func.as_ref() {
            if let Some(written_idxs) = summaries.get(callee) {
                for &idx in written_idxs {
                    if let Some(arg_expr) = args.get(idx) {
                        if let Some(p) = leftmost_ptr_ident(arg_expr) {
                            out.insert(p);
                        }
                    }
                }
            } else {
                // Imported helper JIT sub-kernel whose name indicates reduction/histogram/accumulation
                // receiving a global histogram/workspace/count buffer pointer argument.
                let clow = callee.to_ascii_lowercase();
                if clow.contains("sum")
                    || clow.contains("hist")
                    || clow.contains("reduce")
                    || clow.contains("count")
                    || clow.contains("accum")
                {
                    for arg_expr in args {
                        if let Some(p) = leftmost_ptr_ident(arg_expr) {
                            let plow = p.to_ascii_lowercase();
                            if plow.contains("hist")
                                || plow.contains("count")
                                || plow.contains("workspace")
                                || plow.contains("sem")
                                || plow.contains("lock")
                            {
                                out.insert(p);
                            }
                        }
                    }
                }
            }
        }
        for a in args {
            collect_helper_call_written_ptrs(a, summaries, out);
        }
    }
}

fn collect_tl_op_base_ptrs(expr: &PyExpr, op_name: &str, out: &mut BTreeSet<String>) {
    match expr {
        PyExpr::Call {
            func, args, kwargs, ..
        } => {
            if let PyExpr::Attr { base, attr } = func.as_ref() {
                if attr == op_name && matches!(base.as_ref(), PyExpr::Name(m) if m == "tl") {
                    if let Some(first) = args.first() {
                        if let Some(p) = leftmost_ptr_ident(first) {
                            out.insert(p);
                        }
                    }
                }
            }
            for a in args {
                collect_tl_op_base_ptrs(a, op_name, out);
            }
            for (_, v) in kwargs {
                collect_tl_op_base_ptrs(v, op_name, out);
            }
        }
        PyExpr::BinOp { left, right, .. } => {
            collect_tl_op_base_ptrs(left, op_name, out);
            collect_tl_op_base_ptrs(right, op_name, out);
        }
        PyExpr::Unary { expr: sub, .. } => collect_tl_op_base_ptrs(sub, op_name, out),
        PyExpr::IfExp {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_tl_op_base_ptrs(cond, op_name, out);
            collect_tl_op_base_ptrs(then_expr, op_name, out);
            collect_tl_op_base_ptrs(else_expr, op_name, out);
        }
        _ => {}
    }
}

fn leftmost_ptr_ident(expr: &PyExpr) -> Option<String> {
    match expr {
        PyExpr::Name(n) => Some(n.clone()),
        PyExpr::BinOp {
            op: BinOp::Add | BinOp::Sub,
            left,
            right,
        } => leftmost_ptr_ident(left).or_else(|| leftmost_ptr_ident(right)),
        _ => None,
    }
}

fn check_domain3_cpp_stream_and_launch(
    code_lines: &[(usize, String)],
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
) {
    let is_pytorch_ext = raw_lines.iter().any(|l| {
        l.contains("torch/extension.h")
            || l.contains("ATen/")
            || l.contains("at::Tensor")
            || l.contains("torch::Tensor")
            || l.contains("c10::cuda")
            || l.contains("at::cuda")
    });

    let re_split_chevron = static_re!(r"<<<[^\n]*>\s+>\s+>\s*\(");
    let re_semver_eq_trap =
        static_re!(r"__CUDACC_VER_MAJOR__\s*==\s*(\d+)\s*&&\s*__CUDACC_VER_MINOR__\s*>=\s*(\d+)");
    let re_char_device_cast =
        static_re!(r"(?:\(\s*char\s*\)|static_cast<\s*char\s*>)\s*[A-Za-z0-9_.]*get_device\s*\(");
    let re_i64_blockidx_yz = static_re!(
        r"\b(?:const\s+)?(?:int64_t|uint64_t|size_t)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*blockIdx\.([yz])\s*;"
    );
    let re_unchecked_i32_dataptr = static_re!(
        r"(?:static_cast<\s*(?:const\s+)?int32_t\s*\*\s*>|\(\s*(?:const\s+)?int32_t\s*\*\s*\))\s*\(\s*([A-Za-z_][A-Za-z0-9_.]*)\.data_ptr\s*\(\s*\)\s*\)"
    );
    let re_chevron_open = static_re!(r"<<<");
    let full_raw = raw_lines.join("\n");

    for (idx, raw) in raw_lines.iter().enumerate() {
        let no_cmt = raw.split("//").next().unwrap_or(raw);
        let lineno = idx + 1;

        if re_char_device_cast.is_match(no_cmt) {
            diags.push(LintDiagnostic {
                rule_id: "KP51".into(),
                severity: Severity::Warning,
                line: lineno,
                message: "cpp-char-device-id-signedness-bug: casting `get_device()` to `char` turns `-1` (CPU) into `255` on ARM64 where `char` is unsigned; pass `.device()` or `c10::DeviceIndex` (`int8_t`)".into(),
                excerpt: excerpt_of(raw),
            });
        }

        if let Some(caps) = re_i64_blockidx_yz.captures(no_cmt) {
            let ivar = &caps[1];
            let axis = &caps[2];
            if !full_raw.contains(&format!("gridDim.{axis}")) {
                diags.push(LintDiagnostic {
                    rule_id: "KP51".into(),
                    severity: Severity::Warning,
                    line: lineno,
                    message: format!(
                        "cpp-grid-{axis}-65535-limit: 64-bit index `{ivar} = blockIdx.{axis}` lacks a `gridDim.{axis}` grid-stride loop; GPU hardware caps `gridDim.{axis} <= 65535`, failing when outer count > 65535"
                    ),
                    excerpt: excerpt_of(raw),
                });
            }
        }

        if let Some(caps) = re_unchecked_i32_dataptr.captures(no_cmt) {
            let tname = &caps[1];
            if !full_raw.contains("kInt32") && !full_raw.contains("ScalarType::Int") {
                diags.push(LintDiagnostic {
                    rule_id: "KP51".into(),
                    severity: Severity::Warning,
                    line: lineno,
                    message: format!(
                        "cpp-unchecked-i32-data-ptr: untyped `{tname}.data_ptr()` cast to `int32_t*` without `kInt32` check silently misreads default PyTorch `int64` tensors; use `data_ptr<int32_t>()` or `int64_t*`"
                    ),
                    excerpt: excerpt_of(raw),
                });
            }
        }

        // 3c. Split chevron `<<<... > > >(` launch syntax hazard
        if re_split_chevron.is_match(no_cmt) {
            diags.push(LintDiagnostic {
                rule_id: "KP51".into(),
                severity: Severity::Warning,
                line: lineno,
                message: "cpp-split-triple-chevron-launch: `<<<... > > >(` split chevrons break modern Clang/HIP/MACA kernel launch parsing; use contiguous `>>>(`".into(),
                excerpt: excerpt_of(raw),
            });
        }

        // 3d. `__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= K` without `MAJOR > 12`
        if let Some(caps) = re_semver_eq_trap.captures(no_cmt) {
            let maj = &caps[1];
            let prev_line = idx
                .checked_sub(1)
                .and_then(|p| raw_lines.get(p).copied())
                .unwrap_or("");
            let ctx = format!("{prev_line} {no_cmt}");
            if !ctx.contains(&format!("__CUDACC_VER_MAJOR__ > {maj}"))
                && !ctx.contains(&format!("__CUDACC_VER_MAJOR__>{maj}"))
            {
                diags.push(LintDiagnostic {
                    rule_id: "KP51".into(),
                    severity: Severity::Warning,
                    line: lineno,
                    message: format!(
                        "cpp-cudacc-major-version-trap: `__CUDACC_VER_MAJOR__ == {maj} && __CUDACC_VER_MINOR__ >= ...` silently disables code paths on CUDA > {maj}; add `__CUDACC_VER_MAJOR__ > {maj} || (...)`"
                    ),
                    excerpt: excerpt_of(raw),
                });
            }
        }
    }

    // 3e. PyTorch C++ extension launching `<<<grid, block>>>` on legacy default stream 0
    if is_pytorch_ext {
        let mut i = 0usize;
        let mut stream_warnings = 0usize;
        while i < code_lines.len() && stream_warnings < 4 {
            let (ln, c) = &code_lines[i];
            if let Some(m) = re_chevron_open.find(c) {
                let mut buf = String::from(&c[m.end()..]);
                let mut j = i;
                while !buf.contains(">>>") && j + 1 < code_lines.len() && j < i + 6 {
                    j += 1;
                    buf.push(' ');
                    buf.push_str(&code_lines[j].1);
                }
                if let Some(end_pos) = buf.find(">>>") {
                    let launch_cfg = &buf[..end_pos];
                    let arity = count_top_level_commas(launch_cfg) + 1;
                    if arity < 4 {
                        let orig = raw_lines.get(ln.saturating_sub(1)).copied().unwrap_or(c);
                        diags.push(LintDiagnostic {
                            rule_id: "KP51".into(),
                            severity: Severity::Warning,
                            line: *ln,
                            message: format!(
                                "cpp-pytorch-default-stream-launch: PyTorch C++ extension launches `<<<{launch_cfg}>>>` ({arity} args) on legacy default stream 0, racing concurrent ATen streams and breaking CUDA/HIP Graph capture; pass explicit 4th `getCurrentCUDAStream()` argument"
                            ),
                            excerpt: excerpt_of(orig),
                        });
                        stream_warnings += 1;
                    }
                }
                i = j + 1;
                continue;
            }
            i += 1;
        }
    }
}

fn count_top_level_commas(s: &str) -> usize {
    let mut depth = 0i32;
    let mut commas = 0usize;
    for ch in s.chars() {
        match ch {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = (depth - 1).max(0),
            ',' if depth == 0 => commas += 1,
            _ => {}
        }
    }
    commas
}

// ============================================================================
// Domain 4 (`KP52`): Numerical Precision, Guard Dominance & Split-Bound Domain
// ============================================================================

fn check_domain4_triton_precision_and_bounds(
    module: &PyModule,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    let kp47_lines: BTreeSet<usize> = diags
        .iter()
        .filter(|d| d.rule_id == "KP47")
        .map(|d| d.line)
        .collect();

    for kfn in module.jit_funcs.values() {
        // 4a. Guard-dominance check for online softmax `tl.exp(m_prev - m_new)` over `-inf` maxima
        let end_line = kfn
            .body
            .iter()
            .map(stmt_max_line_local)
            .max()
            .unwrap_or(kfn.line)
            .min(raw_lines.len());
        let start_idx = kfn.line.saturating_sub(1).min(end_line);
        let body_raw = raw_lines[start_idx..end_line]
            .join("\n")
            .to_ascii_lowercase();
        let has_neginf = body_raw.contains("-float('inf')")
            || body_raw.contains("-float(\"inf\")")
            || body_raw.contains("float('-inf')")
            || body_raw.contains("float(\"-inf\")");
        if has_neginf {
            scan_stmts_for_unprotected_online_exp(
                &kfn.body,
                &kfn.name,
                false,
                &kp47_lines,
                raw_lines,
                diags,
                dedup,
            );
        }

        // 4b. Unpromoted low-precision product reduction `tl.sum(a * b, ...)` & split-K loop bound
        let mut raw_loaded: BTreeSet<String> = BTreeSet::new();
        let mut fp32_vars: BTreeSet<String> = BTreeSet::new();
        scan_stmts_precision_and_split_loops(
            &kfn.body,
            &kfn.name,
            &mut raw_loaded,
            &mut fp32_vars,
            raw_lines,
            diags,
            dedup,
        );
    }

    // 4c. Host allocation of normalization statistics (`mean`/`rstd`/`var`/`invstd`/`lse`) with `dtype=input.dtype`
    for func in module.funcs.values().chain(module.methods.values()) {
        if !func.is_triton_jit {
            scan_host_norm_stats_low_prec_alloc(&func.body, &func.name, raw_lines, diags, dedup);
        }
    }
}

fn stmt_max_line_local(st: &PyStmt) -> usize {
    match st {
        PyStmt::Assign { line, .. }
        | PyStmt::AugAssign { line, .. }
        | PyStmt::Return { line, .. }
        | PyStmt::Raise { line }
        | PyStmt::Assert { line, .. }
        | PyStmt::Expr { line, .. } => *line,
        PyStmt::If {
            line,
            then_body,
            else_body,
            ..
        } => then_body
            .iter()
            .chain(else_body.iter())
            .map(stmt_max_line_local)
            .max()
            .unwrap_or(*line)
            .max(*line),
        PyStmt::For { line, body, .. } | PyStmt::While { line, body, .. } => body
            .iter()
            .map(stmt_max_line_local)
            .max()
            .unwrap_or(*line)
            .max(*line),
    }
}

fn scan_stmts_for_unprotected_online_exp(
    stmts: &[PyStmt],
    kname: &str,
    dominated_by_inf_guard: bool,
    kp47_lines: &BTreeSet<usize>,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    for st in stmts {
        match st {
            PyStmt::Assign { line, value, .. }
            | PyStmt::AugAssign { line, value, .. }
            | PyStmt::Expr { line, expr: value } => {
                if !dominated_by_inf_guard && !kp47_lines.contains(line) {
                    check_expr_online_max_diff_exp(
                        value, *line, kname, false, raw_lines, diags, dedup,
                    );
                }
            }
            PyStmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let guards_inf = expr_checks_inf_guard(cond);
                scan_stmts_for_unprotected_online_exp(
                    then_body,
                    kname,
                    dominated_by_inf_guard || guards_inf,
                    kp47_lines,
                    raw_lines,
                    diags,
                    dedup,
                );
                scan_stmts_for_unprotected_online_exp(
                    else_body,
                    kname,
                    dominated_by_inf_guard || guards_inf,
                    kp47_lines,
                    raw_lines,
                    diags,
                    dedup,
                );
            }
            PyStmt::For { body, .. } | PyStmt::While { body, .. } => {
                scan_stmts_for_unprotected_online_exp(
                    body,
                    kname,
                    dominated_by_inf_guard,
                    kp47_lines,
                    raw_lines,
                    diags,
                    dedup,
                );
            }
            _ => {}
        }
    }
}

fn check_expr_online_max_diff_exp(
    expr: &PyExpr,
    line: usize,
    kname: &str,
    inside_where_inf_guard: bool,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    match expr {
        PyExpr::Call {
            func, args, kwargs, ..
        } => {
            if let PyExpr::Attr { base, attr } = func.as_ref() {
                if matches!(base.as_ref(), PyExpr::Name(m) if m == "tl") {
                    if attr == "where" && !args.is_empty() {
                        let guarded = inside_where_inf_guard || expr_checks_inf_guard(&args[0]);
                        for a in &args[1..] {
                            check_expr_online_max_diff_exp(
                                a, line, kname, guarded, raw_lines, diags, dedup,
                            );
                        }
                        return;
                    }
                    if matches!(attr.as_str(), "exp" | "exp2")
                        && args.len() == 1
                        && !inside_where_inf_guard
                    {
                        if let PyExpr::BinOp {
                            op: BinOp::Sub,
                            left,
                            right,
                        } = &args[0]
                        {
                            // Online max rescaling `tl.exp(m_prev - m_new)` where both sides are max variables (`m_*`, `max_*`, `row_max*`)
                            if is_max_like_expr(left)
                                && is_max_like_expr(right)
                                && dedup.insert((
                                    "KP52".into(),
                                    line,
                                    format!("online_exp:{kname}"),
                                ))
                            {
                                let orig =
                                    raw_lines.get(line.saturating_sub(1)).copied().unwrap_or("");
                                diags.push(LintDiagnostic {
                                    rule_id: "KP52".into(),
                                    severity: Severity::Warning,
                                    line,
                                    message: format!(
                                        "dominance-unprotected-online-exp: `tl.{attr}({} - {})` in '{kname}' rescales running maxima without a dominating `tl.where(m_new == -float('inf'), ...)` guard (`-inf - (-inf) = NaN` on all-masked tiles)",
                                        short_expr_label(left),
                                        short_expr_label(right)
                                    ),
                                    excerpt: excerpt_of(orig),
                                });
                            }
                        }
                    }
                }
            }
            for a in args {
                check_expr_online_max_diff_exp(
                    a,
                    line,
                    kname,
                    inside_where_inf_guard,
                    raw_lines,
                    diags,
                    dedup,
                );
            }
            for (_, v) in kwargs {
                check_expr_online_max_diff_exp(
                    v,
                    line,
                    kname,
                    inside_where_inf_guard,
                    raw_lines,
                    diags,
                    dedup,
                );
            }
        }
        PyExpr::BinOp { left, right, .. } => {
            check_expr_online_max_diff_exp(
                left,
                line,
                kname,
                inside_where_inf_guard,
                raw_lines,
                diags,
                dedup,
            );
            check_expr_online_max_diff_exp(
                right,
                line,
                kname,
                inside_where_inf_guard,
                raw_lines,
                diags,
                dedup,
            );
        }
        _ => {}
    }
}

fn is_max_like_expr(expr: &PyExpr) -> bool {
    match expr {
        PyExpr::Name(nm) => {
            let l = nm.to_ascii_lowercase();
            l == "m"
                || l.starts_with("m_")
                || l.ends_with("_m")
                || l.contains("max")
                || l.starts_with("b_m")
        }
        PyExpr::Subscript { base, .. } => is_max_like_expr(base),
        _ => false,
    }
}

fn expr_checks_inf_guard(expr: &PyExpr) -> bool {
    match expr {
        PyExpr::Str(s) => s.eq_ignore_ascii_case("inf") || s.eq_ignore_ascii_case("-inf"),
        PyExpr::Float(v) => !v.is_finite() || *v <= -1e20,
        PyExpr::Call { func, args, .. } => {
            if matches!(func.as_ref(), PyExpr::Name(n) if n == "float")
                && args.iter().any(expr_checks_inf_guard)
            {
                return true;
            }
            args.iter().any(expr_checks_inf_guard)
        }
        PyExpr::Unary { expr: sub, .. } => expr_checks_inf_guard(sub),
        PyExpr::BinOp { left, right, .. } => {
            expr_checks_inf_guard(left) || expr_checks_inf_guard(right)
        }
        _ => false,
    }
}

fn scan_stmts_precision_and_split_loops(
    stmts: &[PyStmt],
    kname: &str,
    raw_loaded: &mut BTreeSet<String>,
    fp32_vars: &mut BTreeSet<String>,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    for st in stmts {
        match st {
            PyStmt::Assign {
                line,
                target,
                value,
            } => {
                check_expr_unpromoted_prod_sum(
                    value, *line, kname, raw_loaded, fp32_vars, raw_lines, diags, dedup,
                );
                if let AssignTarget::Name(nm) = target {
                    if expr_has_fp32_or_fp64_cast(value) || expr_is_fp32_accumulator(value) {
                        fp32_vars.insert(nm.clone());
                        raw_loaded.remove(nm);
                    } else if is_index_load_expr(value) && !is_index_var_name(nm) {
                        raw_loaded.insert(nm.clone());
                    }
                }
            }
            PyStmt::AugAssign {
                line,
                target: _,
                value,
                ..
            } => {
                check_expr_unpromoted_prod_sum(
                    value, *line, kname, raw_loaded, fp32_vars, raw_lines, diags, dedup,
                );
            }
            PyStmt::For {
                line, iter, body, ..
            } => {
                if is_unclamped_split_range(iter)
                    && dedup.insert(("KP52".into(), *line, format!("split_range:{kname}")))
                {
                    let orig = raw_lines.get(line.saturating_sub(1)).copied().unwrap_or("");
                    diags.push(LintDiagnostic {
                        rule_id: "KP52".into(),
                        severity: Severity::Warning,
                        line: *line,
                        message: format!(
                            "unclamped-split-k-loop-bound: `range(pid * step, (pid + 1) * step)` in '{kname}' omits `tl.minimum((pid + 1) * step, tl.cdiv(K, BLOCK_K))` tail clamp on uneven split-K workloads"
                        ),
                        excerpt: excerpt_of(orig),
                    });
                }
                scan_stmts_precision_and_split_loops(
                    body, kname, raw_loaded, fp32_vars, raw_lines, diags, dedup,
                );
            }
            PyStmt::If {
                then_body,
                else_body,
                ..
            } => {
                scan_stmts_precision_and_split_loops(
                    then_body, kname, raw_loaded, fp32_vars, raw_lines, diags, dedup,
                );
                scan_stmts_precision_and_split_loops(
                    else_body, kname, raw_loaded, fp32_vars, raw_lines, diags, dedup,
                );
            }
            PyStmt::While { body, .. } => {
                scan_stmts_precision_and_split_loops(
                    body, kname, raw_loaded, fp32_vars, raw_lines, diags, dedup,
                );
            }
            PyStmt::Expr { line, expr } => {
                check_expr_unpromoted_prod_sum(
                    expr, *line, kname, raw_loaded, fp32_vars, raw_lines, diags, dedup,
                );
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_expr_unpromoted_prod_sum(
    expr: &PyExpr,
    line: usize,
    kname: &str,
    raw_loaded: &BTreeSet<String>,
    fp32_vars: &BTreeSet<String>,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    match expr {
        PyExpr::Call {
            func, args, kwargs, ..
        } => {
            if let PyExpr::Attr { base, attr } = func.as_ref() {
                if attr == "sum"
                    && matches!(base.as_ref(), PyExpr::Name(m) if m == "tl")
                    && !args.is_empty()
                {
                    let has_dtype_kw = kwargs.iter().any(|(k, _)| k.as_deref() == Some("dtype"));
                    if !has_dtype_kw {
                        if let PyExpr::BinOp {
                            op: BinOp::Mul,
                            left,
                            right,
                        } = &args[0]
                        {
                            if let (PyExpr::Name(a), PyExpr::Name(b)) =
                                (left.as_ref(), right.as_ref())
                            {
                                if raw_loaded.contains(a)
                                    && raw_loaded.contains(b)
                                    && !fp32_vars.contains(a)
                                    && !fp32_vars.contains(b)
                                    && dedup.insert((
                                        "KP52".into(),
                                        line,
                                        format!("low_prec_sum:{kname}:{a}:{b}"),
                                    ))
                                {
                                    let orig = raw_lines
                                        .get(line.saturating_sub(1))
                                        .copied()
                                        .unwrap_or("");
                                    diags.push(LintDiagnostic {
                                        rule_id: "KP52".into(),
                                        severity: Severity::Warning,
                                        line,
                                        message: format!(
                                            "triton-low-precision-product-sum: `tl.sum({a} * {b}, ...)` in '{kname}' multiplies and reduces raw loaded tensors without `.to(tl.float32)` upcast, risking FP16 overflow / BF16 cancellation"
                                        ),
                                        excerpt: excerpt_of(orig),
                                    });
                                }
                            }
                        }
                    }
                }
            }
            for a in args {
                check_expr_unpromoted_prod_sum(
                    a, line, kname, raw_loaded, fp32_vars, raw_lines, diags, dedup,
                );
            }
            for (_, v) in kwargs {
                check_expr_unpromoted_prod_sum(
                    v, line, kname, raw_loaded, fp32_vars, raw_lines, diags, dedup,
                );
            }
        }
        PyExpr::BinOp {
            op, left, right, ..
        } => {
            // 4e. Pre-downcast unscaled `tl.dot(X.to(low_dtype), Y) * scale`: downcasting unscaled
            //     attention scores `X` to FP16/BF16 before multiplying by `scale` overflows FP16 (>65504)
            //     or underflows small gradients; prefer `tl.dot((X * scale).to(low_dtype), Y)`.
            if *op == BinOp::Mul {
                if let Some(mat_name) = match_post_dot_scale_after_downcast(left, right)
                    .or_else(|| match_post_dot_scale_after_downcast(right, left))
                {
                    if dedup.insert((
                        "KP52".into(),
                        line,
                        format!("post_dot_scale:{kname}:{mat_name}"),
                    )) {
                        let orig = raw_lines.get(line.saturating_sub(1)).copied().unwrap_or("");
                        diags.push(LintDiagnostic {
                            rule_id: "KP52".into(),
                            severity: Severity::Warning,
                            line,
                            message: format!(
                                "triton-post-downcast-dot-scale: `tl.dot({mat_name}.to(...), ...) * scale` in '{kname}' downcasts unscaled `{mat_name}` before applying `scale`, risking FP16 overflow/underflow; scale in FP32 via `({mat_name} * scale).to(...)`"
                            ),
                            excerpt: excerpt_of(orig),
                        });
                    }
                }
            }
            check_expr_unpromoted_prod_sum(
                left, line, kname, raw_loaded, fp32_vars, raw_lines, diags, dedup,
            );
            check_expr_unpromoted_prod_sum(
                right, line, kname, raw_loaded, fp32_vars, raw_lines, diags, dedup,
            );
        }
        _ => {}
    }
}

fn match_post_dot_scale_after_downcast(dot_side: &PyExpr, scale_side: &PyExpr) -> Option<String> {
    let is_scale = matches!(
        scale_side,
        PyExpr::Name(s) if s.to_ascii_lowercase().contains("scale")
    );
    if !is_scale {
        return None;
    }
    match dot_side {
        PyExpr::Call { func, args, .. } => {
            if let PyExpr::Attr { base, attr } = func.as_ref() {
                if attr == "dot" && matches!(base.as_ref(), PyExpr::Name(m) if m == "tl") {
                    for a in args.iter().take(2) {
                        if let PyExpr::Call {
                            func: cfn,
                            args: cargs,
                            ..
                        } = a
                        {
                            if let PyExpr::Attr {
                                base: cbase,
                                attr: cattr,
                            } = cfn.as_ref()
                            {
                                if cattr == "to"
                                    && cargs.len() == 1
                                    && !expr_has_fp32_or_fp64_cast(&cargs[0])
                                {
                                    if let PyExpr::Name(mn) = cbase.as_ref() {
                                        return Some(mn.clone());
                                    }
                                }
                            }
                        }
                    }
                }
            }
            None
        }
        PyExpr::BinOp {
            op: BinOp::Add | BinOp::Sub,
            left,
            right,
        } => match_post_dot_scale_after_downcast(left, scale_side)
            .or_else(|| match_post_dot_scale_after_downcast(right, scale_side)),
        _ => None,
    }
}

fn expr_has_fp32_or_fp64_cast(expr: &PyExpr) -> bool {
    match expr {
        PyExpr::Name(n) => n.contains("float32") || n.contains("float64"),
        PyExpr::Attr { base, attr } => {
            attr.contains("float32") || attr.contains("float64") || expr_has_fp32_or_fp64_cast(base)
        }
        PyExpr::Call {
            func, args, kwargs, ..
        } => {
            expr_has_fp32_or_fp64_cast(func)
                || args.iter().any(expr_has_fp32_or_fp64_cast)
                || kwargs.iter().any(|(_, v)| expr_has_fp32_or_fp64_cast(v))
        }
        PyExpr::BinOp { left, right, .. } => {
            expr_has_fp32_or_fp64_cast(left) || expr_has_fp32_or_fp64_cast(right)
        }
        _ => false,
    }
}

fn expr_is_fp32_accumulator(expr: &PyExpr) -> bool {
    match expr {
        PyExpr::Call { func, .. } => {
            if let PyExpr::Attr { base, attr } = func.as_ref() {
                matches!(base.as_ref(), PyExpr::Name(m) if m == "tl")
                    && matches!(attr.as_str(), "zeros" | "full" | "dot")
            } else {
                false
            }
        }
        _ => false,
    }
}

fn is_unclamped_split_range(iter: &PyExpr) -> bool {
    let PyExpr::Call { func, args, .. } = iter else {
        return false;
    };
    let is_range = match func.as_ref() {
        PyExpr::Name(n) => n == "range",
        PyExpr::Attr { base, attr } => {
            attr == "range" && matches!(base.as_ref(), PyExpr::Name(m) if m == "tl")
        }
        _ => false,
    };
    if !is_range || args.len() < 2 {
        return false;
    }
    // Match `range(pid * step, (pid + 1) * step)` where upper bound is pure `(pid + 1) * step` without `min`/`minimum`
    let (
        PyExpr::BinOp {
            op: BinOp::Mul,
            left: l0,
            right: r0,
        },
        PyExpr::BinOp {
            op: BinOp::Mul,
            left: l1,
            right: r1,
        },
    ) = (&args[0], &args[1])
    else {
        return false;
    };
    let (PyExpr::Name(pid0), PyExpr::Name(step0)) = (l0.as_ref(), r0.as_ref()) else {
        return false;
    };
    let PyExpr::Name(step1) = r1.as_ref() else {
        return false;
    };
    if step0 != step1 {
        return false;
    }
    matches!(
        l1.as_ref(),
        PyExpr::BinOp {
            op: BinOp::Add,
            left,
            right,
        } if matches!(left.as_ref(), PyExpr::Name(p) if p == pid0)
            && matches!(right.as_ref(), PyExpr::Int(1))
    )
}

fn scan_host_norm_stats_low_prec_alloc(
    stmts: &[PyStmt],
    fn_name: &str,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    for st in stmts {
        match st {
            PyStmt::Assign {
                line,
                target: AssignTarget::Name(var),
                value,
            } => {
                if matches!(
                    var.as_str(),
                    "mean" | "rstd" | "invstd" | "var" | "variance" | "lse"
                ) && is_torch_alloc_with_raw_input_dtype(value)
                    && dedup.insert(("KP52".into(), *line, format!("norm_dtype:{fn_name}:{var}")))
                {
                    let orig = raw_lines.get(line.saturating_sub(1)).copied().unwrap_or("");
                    diags.push(LintDiagnostic {
                        rule_id: "KP52".into(),
                        severity: Severity::Warning,
                        line: *line,
                        message: format!(
                            "host-norm-stats-low-precision-dtype: `{var}` in '{fn_name}' allocates reduction statistics with raw `input.dtype`; FP16/BF16 statistics lose backward precision — promote via `torch.promote_types(input.dtype, torch.float32)`"
                        ),
                        excerpt: excerpt_of(orig),
                    });
                }
            }
            PyStmt::If {
                then_body,
                else_body,
                ..
            } => {
                scan_host_norm_stats_low_prec_alloc(then_body, fn_name, raw_lines, diags, dedup);
                scan_host_norm_stats_low_prec_alloc(else_body, fn_name, raw_lines, diags, dedup);
            }
            PyStmt::For { body, .. } | PyStmt::While { body, .. } => {
                scan_host_norm_stats_low_prec_alloc(body, fn_name, raw_lines, diags, dedup);
            }
            _ => {}
        }
    }
}

fn is_torch_alloc_with_raw_input_dtype(expr: &PyExpr) -> bool {
    let PyExpr::Call { func, kwargs, .. } = expr else {
        return false;
    };
    let is_torch_alloc = match func.as_ref() {
        PyExpr::Attr { base, attr } => {
            matches!(base.as_ref(), PyExpr::Name(m) if m == "torch")
                && matches!(attr.as_str(), "empty" | "zeros")
        }
        _ => false,
    };
    if !is_torch_alloc {
        return false;
    }
    kwargs.iter().any(|(k, v)| {
        k.as_deref() == Some("dtype")
            && matches!(
                v,
                PyExpr::Attr { base, attr }
                    if attr == "dtype" && matches!(base.as_ref(), PyExpr::Name(_))
            )
    })
}

fn check_domain4_cpp_ceil_div_bounds(
    code_lines: &[(usize, String)],
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
) {
    let re_floor_div_gran = static_re!(
        r"\b(?:const\s+)?(?:int|int32_t|uint32_t|unsigned|size_t|int64_t)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*/\s*([A-Za-z_][A-Za-z0-9_]*(?:granularity|group_size|block_size)[A-Za-z0-9_]*)\s*;"
    );
    for (ln, code) in code_lines {
        if let Some(caps) = re_floor_div_gran.captures(code) {
            let lhs = &caps[1];
            let num = &caps[2];
            let gran = &caps[3];
            let orig = raw_lines.get(ln.saturating_sub(1)).copied().unwrap_or(code);
            diags.push(LintDiagnostic {
                rule_id: "KP52".into(),
                severity: Severity::Warning,
                line: *ln,
                message: format!(
                    "cpp-floor-div-scale-grid: `{lhs} = {num} / {gran}` truncates partial tail blocks when `{num}` is not a multiple of `{gran}`; use `({num} + {gran} - 1) / {gran}`"
                ),
                excerpt: excerpt_of(orig),
            });
        }
    }

    // C++ dual-buffer single-stride aliasing & unguarded global thread indexing checks
    check_cpp_shared_single_stride_and_unguarded_tid(code_lines, raw_lines, diags);
}

fn check_cpp_shared_single_stride_and_unguarded_tid(
    code_lines: &[(usize, String)],
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
) {
    let re_fn_hdr = static_re!(
        r"\b(?:__(?:global|device)__|TL_DEVICE|CUTE_HOST_DEVICE|CUTE_DEVICE|FLASHINFER_INLINE)\b"
    );
    let re_ptr_param = static_re!(r"\*\s*(?:__restrict__\s+)?([A-Za-z_][A-Za-z0-9_]*)\b");
    let re_stride_param = static_re!(
        r"\b(?:int|int32_t|uint32_t|unsigned|int64_t|size_t|ptrdiff_t|index_t)\s+([A-Za-z_][A-Za-z0-9_]*stride[A-Za-z0-9_]*)\b"
    );

    let mut i = 0usize;
    while i < code_lines.len() {
        let (hdr_ln, hdr_code) = &code_lines[i];
        if hdr_code.trim_start().starts_with('#') || !re_fn_hdr.is_match(hdr_code) {
            i += 1;
            continue;
        }
        let is_global = hdr_code.contains("__global__");
        let mut sig_buf = String::new();
        let mut k = i;
        while k < code_lines.len() && k < i + 20 {
            sig_buf.push(' ');
            sig_buf.push_str(&code_lines[k].1);
            if code_lines[k].1.contains('{') || code_lines[k].1.contains(';') {
                break;
            }
            k += 1;
        }
        if k >= code_lines.len() || !code_lines[k].1.contains('{') {
            i += 1;
            continue;
        }

        let ptr_names: Vec<String> = re_ptr_param
            .captures_iter(&sig_buf)
            .map(|c| c[1].to_string())
            .collect();
        let stride_names: Vec<String> = re_stride_param
            .captures_iter(&sig_buf)
            .map(|c| c[1].to_string())
            .collect();

        // Collect function body lines up to matching `}`
        let mut depth = 0i32;
        let body_start = k;
        let mut body_end = k;
        while body_end < code_lines.len() {
            let bc = &code_lines[body_end].1;
            depth += bc.bytes().filter(|&b| b == b'{').count() as i32;
            depth -= bc.bytes().filter(|&b| b == b'}').count() as i32;
            if depth <= 0 && body_end >= body_start {
                break;
            }
            body_end += 1;
        }
        let body_slice = &code_lines[body_start..=body_end.min(code_lines.len() - 1)];
        let body_joined: String = body_slice
            .iter()
            .map(|(_, s)| s.as_str())
            .collect::<Vec<_>>()
            .join("\n");

        // 1) Cross-buffer single-stride aliasing: >=2 distinct pointer params exist, only 1 `stride` param exists,
        //    and at least one pointer indexes `[... * stride]` while another pointer lacks its own stride parameter.
        if ptr_names.len() >= 2 && stride_names.len() == 1 && stride_names[0] == "stride" {
            let mut strided_ptrs = 0usize;
            let mut used_ptrs = 0usize;
            for p in &ptr_names {
                if body_joined.contains(p.as_str()) {
                    used_ptrs += 1;
                }
                let pat = format!(r"\b{}\s*\[[^\]]*\bstride\b", regex::escape(p));
                if Regex::new(&pat).is_ok_and(|re| re.is_match(&body_joined)) {
                    strided_ptrs += 1;
                }
            }
            if strided_ptrs >= 1 && used_ptrs >= 2 {
                let orig = raw_lines
                    .get(hdr_ln.saturating_sub(1))
                    .copied()
                    .unwrap_or(hdr_code);
                diags.push(LintDiagnostic {
                    rule_id: "KP50".into(),
                    severity: Severity::Warning,
                    line: *hdr_ln,
                    message: "cpp-cross-buffer-shared-single-stride: multi-buffer kernel declares only a single `stride` parameter; pass separate `src_stride` and `dst_stride` so non-contiguous views do not alias compact strides".into(),
                    excerpt: excerpt_of(orig),
                });
            }
        }

        // 2) Entry basic-block unguarded global thread indexing (`ptr[tid]` before any `if` / `for` / `while` / `?`)
        let has_thread_bound_hint = is_global
            || body_joined.contains("NUM_EXPERTS")
            || body_joined.contains("num_experts")
            || sig_buf.contains("num_")
            || sig_buf.contains(" N,")
            || sig_buf.contains(" N)");
        if has_thread_bound_hint && !ptr_names.is_empty() && body_joined.contains("threadIdx.x") {
            for (bln, bc) in body_slice.iter().skip(1) {
                if bc.contains("if ")
                    || bc.contains("if(")
                    || bc.contains("for ")
                    || bc.contains("for(")
                    || bc.contains("while ")
                    || bc.contains("while(")
                    || bc.contains('?')
                    || bc.contains("return")
                {
                    break;
                }
                if ptr_names
                    .iter()
                    .any(|p| bc.contains(&format!("{p}[tid]")) || bc.contains(&format!("{p}[idx]")))
                {
                    let orig = raw_lines.get(bln.saturating_sub(1)).copied().unwrap_or(bc);
                    diags.push(LintDiagnostic {
                        rule_id: "KP51".into(),
                        severity: Severity::Warning,
                        line: *bln,
                        message: "cpp-entry-unguarded-global-thread-index: `__global__` entry block dereferences global pointer `[tid]` before any bounds guard (`if (tid < N)`), risking OOB load/store on non-multiple problem sizes".into(),
                        excerpt: excerpt_of(orig),
                    });
                    break;
                }
            }
        }

        i = (body_end + 1).max(i + 1);
    }
}
