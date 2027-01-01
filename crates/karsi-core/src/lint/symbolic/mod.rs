//! Pure-Rust Joint Host-to-Kernel Symbolic Verifier (Dual-Number AD + Corner-World Sieve +
//! Cross-Vendor NVIDIA / AMD / MetaX Protocol Checker).
//!
//! Replaces external Python + Z3 `QF_LIA / QF_NIA / QF_BV` SMT queries (median 24.5 ms,
//! Track 1 median 688 ms, max 6.37 s) with deterministic zero-allocation / arena-light
//! Rust abstract interpretation:
//!   - 6-world concrete shape & non-contiguous stride corner evaluation + forward-mode
//!     integer automatic differentiation (`d(offset)/d(stride_m)`) for Python + `@triton.jit`
//!   - Finite 256-state (`lane in 0..64, v in 0..4`) bitvector verification for MetaX Wave64 MMA,
//!     divergent warp/CTA barrier verification, Wave64 shuffle truncation, and 32-bit pointer
//!     multiplication overflow analysis for CUDA / HIP / MACA C++.

pub mod abstract_domains;
pub mod cpp_verify;
pub(super) mod name_scope;
pub mod py_ast;
mod recurring_defects;
#[cfg(test)]
mod reference_sig_test;
pub mod triton_eval;

use std::collections::{BTreeMap, BTreeSet};

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::OnceLock;

use super::{
    build_report, strip_comments_and_strings_for_lang, LintDiagnostic, LintReport, PreflightPolicy,
};

macro_rules! static_re {
    ($pat:literal $(,)?) => {{
        static RE: OnceLock<Regex> = OnceLock::new();
        RE.get_or_init(|| Regex::new($pat).expect("valid static regex"))
    }};
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DimSpec {
    Const(i64),
    Axis(String),
    Mul(Box<DimSpec>, Box<DimSpec>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SymbolicBoundKind {
    NonNegLt,
    IdxOrNeg1Lt,
    PosLe,
    IndptrLe,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OperatorSig {
    pub name: String,
    pub input_names: Vec<String>,
    pub input_shapes: Vec<Vec<DimSpec>>,
    pub input_dtypes: Vec<String>,
    pub output_shapes: Vec<Vec<DimSpec>>,
    pub output_names: Vec<String>,
    pub destination_passing_style: bool,
    pub value_bounds: BTreeMap<usize, (SymbolicBoundKind, DimSpec, i64)>,
}

impl OperatorSig {
    pub fn parse_dim_token(tok: &str, axes: Option<&Value>) -> DimSpec {
        let t = tok.trim();
        if let Ok(v) = t.parse::<i64>() {
            return DimSpec::Const(v);
        }
        if let Some(ax_obj) = axes.and_then(Value::as_object) {
            if let Some(spec) = ax_obj.get(t) {
                if spec.get("type").and_then(Value::as_str) == Some("const") {
                    if let Some(v) = spec.get("value").and_then(Value::as_i64) {
                        return DimSpec::Const(v);
                    }
                }
            }
        }
        if let Some((l, r)) = t.split_once('*') {
            return DimSpec::Mul(
                Box::new(Self::parse_dim_token(l, axes)),
                Box::new(Self::parse_dim_token(r, axes)),
            );
        }
        DimSpec::Axis(t.to_string())
    }

    /// Construct an `OperatorSig` from a FlashInfer-Bench `definition.json` string,
    /// preserving exact JSON parameter declaration order (avoiding `BTreeMap` key alphabetical sorting).
    pub fn from_flashinfer_json_str(raw_json: &str, dps: bool) -> Option<Self> {
        let defn: Value = serde_json::from_str(raw_json).ok()?;
        let in_order = extract_json_object_key_order(raw_json, "inputs");
        let out_order = extract_json_object_key_order(raw_json, "outputs");
        Self::from_flashinfer_value_ordered(&defn, dps, &in_order, &out_order)
    }

    /// Construct an `OperatorSig` from a parsed `Value` (falls back to map iteration order if unordered).
    pub fn from_flashinfer_json(defn: &Value, dps: bool) -> Option<Self> {
        Self::from_flashinfer_value_ordered(defn, dps, &[], &[])
    }

    fn from_flashinfer_value_ordered(
        defn: &Value,
        dps: bool,
        in_order: &[String],
        out_order: &[String],
    ) -> Option<Self> {
        let obj = defn.as_object()?;
        let axes = obj.get("axes");
        let inputs = obj.get("inputs")?.as_object()?;

        let mut in_names = Vec::new();
        let mut in_shapes = Vec::new();
        let mut in_dtypes = Vec::new();
        let mut cache_page_axis: Option<String> = None;
        let mut cache_page_size: i64 = 1;

        let ordered_in_keys: Vec<&String> =
            if in_order.len() == inputs.len() && in_order.iter().all(|k| inputs.contains_key(k)) {
                in_order.iter().collect()
            } else {
                inputs.keys().collect()
            };

        for nm in ordered_in_keys {
            let Some(spec) = inputs.get(nm) else {
                continue;
            };
            let shp = resolve_json_shape(spec.get("shape"), axes);
            let dt = spec
                .get("dtype")
                .and_then(Value::as_str)
                .unwrap_or("float32")
                .to_string();
            if nm.contains("cache") && shp.len() >= 3 {
                if let (DimSpec::Axis(ax), DimSpec::Const(ps)) = (&shp[0], &shp[1]) {
                    cache_page_axis = Some(ax.clone());
                    cache_page_size = *ps;
                }
            }
            in_names.push(nm.clone());
            in_shapes.push(shp);
            in_dtypes.push(dt);
        }

        let mut out_names = Vec::new();
        let mut out_shapes = Vec::new();
        if let Some(outputs) = obj.get("outputs").and_then(Value::as_object) {
            let ordered_out_keys: Vec<&String> = if out_order.len() == outputs.len()
                && out_order.iter().all(|k| outputs.contains_key(k))
            {
                out_order.iter().collect()
            } else {
                outputs.keys().collect()
            };
            for nm in ordered_out_keys {
                if let Some(spec) = outputs.get(nm) {
                    out_names.push(nm.clone());
                    out_shapes.push(resolve_json_shape(spec.get("shape"), axes));
                }
            }
        }

        let ref_src = obj.get("reference").and_then(Value::as_str).unwrap_or("");
        let axes_map = axes.and_then(Value::as_object);
        let mut val_bounds = BTreeMap::new();
        for (idx_i, (nm, dt)) in in_names.iter().zip(in_dtypes.iter()).enumerate() {
            if !dt.contains("int") {
                continue;
            }
            if (nm.contains("indices") || nm.contains("idx")) && cache_page_axis.is_some() {
                let c_ax = DimSpec::Axis(cache_page_axis.clone().unwrap_or_default());
                if ref_src.contains("// page_size")
                    || ref_src.contains("reshape(-1,")
                    || ref_src.contains("view(-1,")
                {
                    val_bounds.insert(
                        idx_i,
                        (SymbolicBoundKind::IdxOrNeg1Lt, c_ax, cache_page_size),
                    );
                } else {
                    val_bounds.insert(idx_i, (SymbolicBoundKind::NonNegLt, c_ax, 1));
                }
            } else if nm.contains("indptr") {
                let has_ax = |k: &str| axes_map.is_some_and(|m| m.contains_key(k));
                if nm.contains("qo") && has_ax("total_q") {
                    val_bounds.insert(
                        idx_i,
                        (
                            SymbolicBoundKind::IndptrLe,
                            DimSpec::Axis("total_q".into()),
                            1,
                        ),
                    );
                } else if nm.contains("kv") && has_ax("num_kv_indices") {
                    val_bounds.insert(
                        idx_i,
                        (
                            SymbolicBoundKind::IndptrLe,
                            DimSpec::Axis("num_kv_indices".into()),
                            1,
                        ),
                    );
                } else if nm.contains("kv") && has_ax("total_kv") {
                    val_bounds.insert(
                        idx_i,
                        (
                            SymbolicBoundKind::IndptrLe,
                            DimSpec::Axis("total_kv".into()),
                            1,
                        ),
                    );
                }
            }
        }

        Some(Self {
            name: obj
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
            input_names: in_names,
            input_shapes: in_shapes,
            input_dtypes: in_dtypes,
            output_shapes: out_shapes,
            output_names: out_names,
            destination_passing_style: dps,
            value_bounds: val_bounds,
        })
    }

    /// Construct an `OperatorSig` from an Atrex-Bench `reference.py` PyTorch `Model` source.
    ///
    /// A signature turns the shape rules into errors, so it holds only what the source states: a
    /// `# [B, H, D]` comment or a full `b, h, d = x.shape` unpack for every input. `None` when one
    /// input has neither; the kernel is then checked without a signature, where a rank read from
    /// its own code counts as a guess.
    pub fn from_atrex_reference(name: &str, ref_src: &str) -> Option<Self> {
        let re_cmt = static_re!(
            r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*torch\.Tensor.*#\s*\[([^\]]+)\]\s*(.*)$"
        );
        let re_in_range = static_re!(r"in\s*\[1,\s*([A-Za-z0-9_]+)\]");
        let mut comment_shapes: BTreeMap<String, (Vec<DimSpec>, String, String)> = BTreeMap::new();
        for line in ref_src.lines() {
            if let Some(caps) = re_cmt.captures(line) {
                let arg_nm = caps[1].to_string();
                let dims = caps[2]
                    .split(',')
                    .map(|t| Self::parse_dim_token(t, None))
                    .collect::<Vec<_>>();
                let rest = caps[3].to_string();
                let dt = if rest.contains("int") {
                    "int32"
                } else {
                    "bfloat16"
                };
                comment_shapes.insert(arg_nm, (dims, dt.into(), rest));
            }
        }

        let module = py_ast::parse_python_module(ref_src);
        let mut init_defaults: BTreeMap<String, i64> = BTreeMap::new();
        if let Some(init_fn) = module.methods.get("Model.__init__") {
            for (p, def_opt) in init_fn.params.iter().zip(init_fn.defaults.iter()) {
                if let Some(py_ast::PyExpr::Int(v)) = def_opt {
                    init_defaults.insert(p.clone(), *v);
                }
            }
        }
        let fwd_fn = module
            .methods
            .get("Model.forward")
            .or_else(|| module.funcs.get("forward"))?;
        let shape_unpacks = shape_unpacks_of_params(&fwd_fn.body);

        let mut in_names = Vec::new();
        let mut in_shapes = Vec::new();
        let mut in_dtypes = Vec::new();
        let mut val_bounds = BTreeMap::new();
        let args = fwd_fn.params.iter().filter(|p| p.as_str() != "self");
        for (idx_i, a) in args.enumerate() {
            if let Some((shp, dt, rest)) = comment_shapes.get(a) {
                let resolved = shp
                    .iter()
                    .map(|d| resolve_init_dim(d, &init_defaults))
                    .collect::<Vec<_>>();
                in_shapes.push(resolved);
                in_dtypes.push(dt.clone());
                if let Some(mc) = re_in_range.captures(rest) {
                    val_bounds.insert(
                        idx_i,
                        (
                            SymbolicBoundKind::PosLe,
                            DimSpec::Axis(mc[1].to_string()),
                            1,
                        ),
                    );
                }
            } else {
                let unpacked = shape_unpacks.get(a)?;
                in_shapes.push(unpacked.iter().cloned().map(DimSpec::Axis).collect());
                in_dtypes.push("bfloat16".into());
            }
            in_names.push(a.clone());
        }

        let mut sig = Self {
            name: name.to_string(),
            input_names: in_names,
            input_shapes: in_shapes,
            input_dtypes: in_dtypes,
            value_bounds: val_bounds,
            ..Default::default()
        };
        if let Some(rank) = returned_rank(&fwd_fn.body, &sig.input_names, &sig.input_shapes) {
            sig.output_names = vec!["output".into()];
            sig.output_shapes = vec![(0..rank)
                .map(|i| DimSpec::Axis(format!("out_d{i}")))
                .collect()];
        }
        Some(sig)
    }
}

fn extract_json_object_key_order(raw_json: &str, section_key: &str) -> Vec<String> {
    let needle = format!("\"{section_key}\"");
    let mut search_from = 0usize;
    while let Some(rel) = raw_json[search_from..].find(&needle) {
        let after_key = &raw_json[search_from + rel + needle.len()..];
        let trimmed = after_key.trim_start();
        if let Some(after_colon) = trimmed.strip_prefix(':') {
            let after_c = after_colon.trim_start();
            if after_c.starts_with('{') {
                return parse_immediate_json_object_keys(after_c);
            }
        }
        search_from += rel + needle.len();
    }
    Vec::new()
}

fn parse_immediate_json_object_keys(obj_slice: &str) -> Vec<String> {
    let mut keys = Vec::new();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    let mut str_start = 0usize;
    let mut last_str: Option<String> = None;

    for (i, ch) in obj_slice.char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
                if depth == 1 {
                    last_str = Some(obj_slice[str_start..i].to_string());
                }
            }
            continue;
        }
        match ch {
            '"' => {
                in_str = true;
                str_start = i + 1;
            }
            '{' | '[' => {
                depth += 1;
            }
            '}' | ']' => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            ':' if depth == 1 => {
                if let Some(k) = last_str.take() {
                    keys.push(k);
                }
            }
            ',' if depth == 1 => {
                last_str = None;
            }
            _ => {}
        }
    }
    keys
}

fn resolve_json_shape(raw: Option<&Value>, axes: Option<&Value>) -> Vec<DimSpec> {
    let Some(arr) = raw.and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .map(|item| {
            if let Some(n) = item.as_i64() {
                DimSpec::Const(n)
            } else if let Some(s) = item.as_str() {
                OperatorSig::parse_dim_token(s, axes)
            } else {
                DimSpec::Axis("D".into())
            }
        })
        .collect()
}

fn resolve_init_dim(d: &DimSpec, init_defaults: &BTreeMap<String, i64>) -> DimSpec {
    match d {
        DimSpec::Const(v) => DimSpec::Const(*v),
        DimSpec::Axis(s) => {
            if s == "D" {
                if let Some(&v) = init_defaults
                    .get("hidden_size")
                    .or_else(|| init_defaults.get("head_dim"))
                {
                    return DimSpec::Const(v);
                }
            } else if s == "H_q" {
                if let Some(&v) = init_defaults.get("num_heads") {
                    return DimSpec::Const(v);
                }
            } else if s == "H_kv" {
                if let Some(&v) = init_defaults.get("num_kv_heads") {
                    return DimSpec::Const(v);
                }
            }
            DimSpec::Axis(s.clone())
        }
        DimSpec::Mul(a, b) => {
            let ra = resolve_init_dim(a, init_defaults);
            let rb = resolve_init_dim(b, init_defaults);
            if let (DimSpec::Const(va), DimSpec::Const(vb)) = (&ra, &rb) {
                DimSpec::Const(va.saturating_mul(*vb))
            } else {
                DimSpec::Mul(Box::new(ra), Box::new(rb))
            }
        }
    }
}

/// The full `a, b = x.shape` unpacks of names that the body has not assigned before.
fn shape_unpacks_of_params(stmts: &[py_ast::PyStmt]) -> BTreeMap<String, Vec<String>> {
    let mut unpacks = BTreeMap::new();
    let mut rebound: BTreeSet<&str> = BTreeSet::new();
    for st in stmts {
        let py_ast::PyStmt::Assign { target, value, .. } = st else {
            continue;
        };
        if let (py_ast::AssignTarget::Tuple(names), py_ast::PyExpr::Attr { base, attr }) =
            (target, value)
        {
            if let py_ast::PyExpr::Name(t) = base.as_ref() {
                let full = attr == "shape" && !names.iter().any(|n| n.starts_with('*'));
                if full && !rebound.contains(t.as_str()) {
                    unpacks.insert(t.clone(), names.clone());
                }
            }
        }
        match target {
            py_ast::AssignTarget::Name(n) => {
                rebound.insert(n);
            }
            py_ast::AssignTarget::Tuple(names) => rebound.extend(names.iter().map(String::as_str)),
            _ => {}
        }
    }
    unpacks
}

/// Rank of the tensor that the body returns, if every step to it has a known rank.
fn returned_rank(
    stmts: &[py_ast::PyStmt],
    in_names: &[String],
    in_shapes: &[Vec<DimSpec>],
) -> Option<usize> {
    let mut ranks: BTreeMap<String, usize> = in_names
        .iter()
        .zip(in_shapes.iter())
        .map(|(n, s)| (n.clone(), s.len()))
        .collect();
    for st in stmts {
        match st {
            py_ast::PyStmt::Assign { target, value, .. } => match target {
                py_ast::AssignTarget::Name(nm) => {
                    match expr_rank(value, &ranks) {
                        Some(rk) => ranks.insert(nm.clone(), rk),
                        None => ranks.remove(nm),
                    };
                }
                py_ast::AssignTarget::Tuple(names) => {
                    for nm in names {
                        ranks.remove(nm.trim_start_matches('*'));
                    }
                }
                _ => {}
            },
            py_ast::PyStmt::Return { value, .. } => {
                return value.as_ref().and_then(|v| expr_rank(v, &ranks))
            }
            py_ast::PyStmt::Expr { .. } => {}
            // A branch or a loop can rebind any name.
            _ => return None,
        }
    }
    None
}

fn expr_rank(expr: &py_ast::PyExpr, ranks: &BTreeMap<String, usize>) -> Option<usize> {
    use py_ast::PyExpr;
    const KEEPS_RANK: [&str; 8] = [
        "to",
        "float",
        "bfloat16",
        "half",
        "contiguous",
        "clone",
        "tanh",
        "sigmoid",
    ];
    match expr {
        PyExpr::Name(n) => ranks.get(n).copied(),
        PyExpr::Int(_) | PyExpr::Float(_) => Some(0),
        PyExpr::BinOp { left, right, .. } => {
            Some(expr_rank(left, ranks)?.max(expr_rank(right, ranks)?))
        }
        PyExpr::Call { func, args, .. } => {
            let PyExpr::Attr { base, attr } = func.as_ref() else {
                return None;
            };
            let of_torch = matches!(base.as_ref(), PyExpr::Name(n) if n == "torch");
            match attr.as_str() {
                a if KEEPS_RANK.contains(&a) => {
                    expr_rank(if of_torch { args.first()? } else { base }, ranks)
                }
                "reshape" | "view" if !of_torch => match args.as_slice() {
                    [PyExpr::Tuple(dims)] => Some(dims.len()),
                    [_] => None,
                    dims => Some(dims.len()),
                },
                _ => None,
            }
        }
        _ => None,
    }
}

/// Standalone symbolic verification entry point accepting an optional explicit `OperatorSig`.
pub fn verify_kernel_symbolic_with_sig(
    source: &str,
    policy: &PreflightPolicy,
    sig: Option<&OperatorSig>,
) -> LintReport {
    let raw_lines: Vec<&str> = source.lines().collect();
    let lang_low = policy.language.to_ascii_lowercase();
    let is_cuda_cpp = matches!(lang_low.as_str(), "cuda" | "cpp" | "c" | "maca" | "hip")
        || (lang_low == "auto"
            && !source.contains("def ")
            && !source.contains("@triton")
            && (source.contains("__global__")
                || source.contains("__device__")
                || source.contains("threadIdx")
                || source.contains("__builtin_mxc_")));
    let is_triton = !is_cuda_cpp
        && (source.contains("@triton.jit")
            || source.contains("@gluon.jit")
            || source.contains("@triton.autotune")
            || source.contains("triton.language")
            || source.contains("tl.arange")
            || source.contains("tl.program_id")
            || source.contains("tl.load")
            || source.contains("tl.store")
            || source.contains("tl.make_block_ptr")
            || source.contains("tl.make_tensor_descriptor"));
    let cpp_code_lines;
    let code_lines_ref: &[(usize, String)] = if is_cuda_cpp {
        cpp_code_lines = strip_comments_and_strings_for_lang(source, true);
        &cpp_code_lines
    } else {
        &[]
    };
    let diags = verify_kernel_symbolic_diags(
        source,
        code_lines_ref,
        &raw_lines,
        is_cuda_cpp,
        is_triton,
        policy,
        sig,
    );
    build_report("kernel-symbolic", diags)
}

/// Internal diagnostic producer invoked both by `lint_kernel_source` (`sig = None`) and
/// `verify_kernel_symbolic_with_sig` (`sig = Some(...)`).
pub(super) fn verify_kernel_symbolic_diags(
    source: &str,
    code_lines: &[(usize, String)],
    raw_lines: &[&str],
    is_cuda_cpp: bool,
    is_triton: bool,
    policy: &PreflightPolicy,
    sig: Option<&OperatorSig>,
) -> Vec<LintDiagnostic> {
    if is_cuda_cpp {
        cpp_verify::verify_native_cpp_kernel(code_lines, raw_lines, policy)
    } else if is_triton {
        let def_sig = policy
            .operator_definition_json
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .and_then(|raw| {
                OperatorSig::from_flashinfer_json_str(raw, policy.destination_passing_style)
            });
        let ref_sig = policy
            .operator_reference_py
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .and_then(|raw| OperatorSig::from_atrex_reference("policy_op", raw));
        let mut diags = triton_eval::verify_triton_python_kernel(
            source,
            raw_lines,
            policy,
            sig.or(def_sig.as_ref()).or(ref_sig.as_ref()),
        );
        recurring_defects::check_python(code_lines, raw_lines, &mut diags);
        diags
    } else {
        Vec::new()
    }
}

pub(super) fn run_symbolic_selftests(check: &mut impl FnMut(&str, bool, &str)) {
    use std::collections::BTreeSet;
    let sym_sig = OperatorSig {
        name: "selftest_op".into(),
        input_names: vec!["x".into(), "v".into()],
        input_shapes: vec![
            vec![DimSpec::Axis("M".into()), DimSpec::Const(64)],
            vec![DimSpec::Axis("M".into()), DimSpec::Const(64)],
        ],
        input_dtypes: vec!["bfloat16".into(), "bfloat16".into()],
        output_names: vec!["out".into()],
        output_shapes: vec![vec![DimSpec::Axis("M".into()), DimSpec::Const(64)]],
        ..Default::default()
    };
    let bad_sym_triton = "\
import torch
import triton
import triton.language as tl

@triton.jit
def _bad_sym_k(x_ptr, v_ptr, out_ptr, sx0, M, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    a = tl.load(x_ptr + pid * 64 + offs, mask=offs < 64)
    logits = tl.load(v_ptr + pid * sx0 + offs, mask=offs < 64, other=float('-inf'))
    m = tl.max(logits, axis=0)
    p = tl.exp(logits - m)
    tl.store(out_ptr + pid * sx0 + offs, a + p)

def run(x, v):
    M = x.shape[0]
    _bad_sym_k.warmup(x, v, x, 64, M, BLOCK_D=64, grid=(1,))
    bad_d = x.stride(3)
    y = x.view(-1)
    out = torch.empty_like(x)
    _bad_sym_k[(M,)](x, v, out, x.stride(0), M + bad_d * 0 + y.numel() * 0, BLOCK_D=64)
    return out.unsqueeze(0)
";
    let r_sym = verify_kernel_symbolic_with_sig(
        bad_sym_triton,
        &PreflightPolicy::default(),
        Some(&sym_sig),
    );
    let sids: BTreeSet<&str> = r_sym
        .diagnostics
        .iter()
        .map(|d| d.rule_id.as_str())
        .collect();
    for want in ["KP41", "KP42", "KP43", "KP47", "KP48"] {
        check(
            &format!("symbolic_triton_hits_{want}"),
            sids.contains(want),
            &format!("missing {want} in {sids:?}"),
        );
    }

    let bad_sym_cpp = "\
__global__ void bad_maca_k(const float* x, float* out, int row_stride) {
    int bid = blockIdx.x;
    int lane = threadIdx.x & 63;
    if (lane < 32) {
        __syncwarp();
    }
    float v = x[bid * row_stride + lane];
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    out[bid] = v;
}
";
    let maca_pol = PreflightPolicy {
        language: "maca".into(),
        target_backend: Some("maca".into()),
        target_warp_size: Some(64),
        ..Default::default()
    };
    let r_cpp = super::lint_kernel_source(bad_sym_cpp, &maca_pol);
    let cids: BTreeSet<&str> = r_cpp
        .diagnostics
        .iter()
        .map(|d| d.rule_id.as_str())
        .collect();
    for want in ["KP44", "KP45", "KP46", "KP50"] {
        check(
            &format!("symbolic_cpp_hits_{want}"),
            cids.contains(want),
            &format!("missing {want} in {cids:?}"),
        );
    }

    let bad_4dom_py = "\
import torch
import triton
import triton.language as tl

def _forgot_jit_k(x_ptr):
    pid = tl.program_id(0)
    tl.store(x_ptr + pid, 0.0)

@triton.autotune(configs=[triton.Config({'BLOCK_M': 256, 'BLOCK_N': 256, 'BLOCK_K': 64}, num_stages=3)], key=['M'])
@triton.jit
def _four_dom_k(a_ptr, b_ptr, hist_ptr, out_ptr, stride_am, eps, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = (
        pid * BLOCK_M
        + tl.arange(0, BLOCK_M)
    )
    a = tl.load(a_ptr + (offs_m[:, None] * stride_am).to(tl.int64))
    b = tl.load(b_ptr + (offs_m[:, None] * stride_am).to(tl.int64))
    tl.atomic_add(hist_ptr + pid, 1)
    h = tl.load(hist_ptr + pid)
    s = tl.sum(a * b, axis=0) + eps.to(tl.float32) + h
    acc = tl.dot(a, b)
    tl.store(out_ptr + pid, s)

def host_wrap(x):
    BK = min(triton.next_power_of_2(x.shape[-1]), 64)
    mean = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
    return mean, BK
";
    let rocm_pol = PreflightPolicy {
        language: "python".into(),
        target_backend: Some("rocm".into()),
        harness_boundary: false,
        ..Default::default()
    };
    let r_4d = super::lint_kernel_source(bad_4dom_py, &rocm_pol);
    let d4_ids: BTreeSet<&str> = r_4d
        .diagnostics
        .iter()
        .map(|d| d.rule_id.as_str())
        .collect();
    for want in ["KP49", "KP50", "KP51", "KP52"] {
        check(
            &format!("symbolic_4dom_hits_{want}"),
            d4_ids.contains(want),
            &format!("missing {want} in {d4_ids:?}"),
        );
    }
}
