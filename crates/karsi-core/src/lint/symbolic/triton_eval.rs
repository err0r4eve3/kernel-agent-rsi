//! 6-World Dual-Number Forward-Mode Integer AD Verifier for Python Host + `@triton.jit` Kernels.
//!
//! Emits:
//! - `KP41`: Host stride/size dim OOB, `.view()` on non-contiguous input, `assert is_contiguous()`,
//!   or output tensor rank mismatch against specification (`OperatorSig`).
//! - `KP42`: Kernel buffer out-of-bounds (`KERNEL_BUFFER_OOB`, including compact `empty_like` written
//!   with non-contiguous input stride, missing `// page_size` division, and unmasked OOB).
//! - `KP43`: Kernel outer stride-invariance violation (`d(offset)/d(stride_m) == 0` when traversing
//!   `idx_m >= 1`) and cross-tensor stride mixup (`v_ptr` indexed using `k.stride()`).
//! - `KP47`: All-masked row softmax `NaN` hazard (`tl.exp(x - m)` over `-inf`-masked values without
//!   guarding `m == -inf`).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::py_ast::{
    eval_const_i64, parse_python_module, AssignTarget, BinOp, PyExpr, PyFunc, PyModule, PyStmt,
    UnaryOp,
};
use super::{DimSpec, OperatorSig, SymbolicBoundKind};
use crate::lint::{excerpt_of, LintDiagnostic, PreflightPolicy, Severity};

const NUM_WORLDS: usize = 2;

const MAX_INLINE_GRADS: usize = 6;

/// Zero-heap-allocation `Copy` dual integer tracking actual strided offset, contiguous reference
/// offset, and up to 6 sparse linear partial derivatives `d(val)/d(stride_var)`.
#[derive(Debug, Clone, Copy)]
struct DualInt {
    val: i64,
    contig: i64,
    len: u8,
    grads: [(u16, i64); MAX_INLINE_GRADS],
}

impl DualInt {
    #[inline]
    fn constant(v: i64) -> Self {
        Self {
            val: v,
            contig: v,
            len: 0,
            grads: [(0, 0); MAX_INLINE_GRADS],
        }
    }

    #[inline]
    fn stride_var(id: u16, strided_val: i64, contig_val: i64) -> Self {
        let mut grads = [(0, 0); MAX_INLINE_GRADS];
        grads[0] = (id, 1);
        Self {
            val: strided_val,
            contig: contig_val,
            len: 1,
            grads,
        }
    }

    #[inline]
    fn grads_slice(&self) -> &[(u16, i64)] {
        &self.grads[..(self.len as usize)]
    }

    #[inline]
    fn has_grads(&self) -> bool {
        self.len > 0
    }

    #[inline]
    fn first_grad(&self) -> Option<(u16, i64)> {
        (self.len > 0).then_some(self.grads[0])
    }

    #[inline]
    fn push_or_accum(&mut self, k: u16, delta: i64) {
        if delta == 0 {
            return;
        }
        let n = self.len as usize;
        for slot in &mut self.grads[..n] {
            if slot.0 == k {
                slot.1 = slot.1.saturating_add(delta);
                return;
            }
        }
        if n < MAX_INLINE_GRADS {
            self.grads[n] = (k, delta);
            self.len += 1;
        }
    }

    #[inline]
    fn compact_nonzero(&mut self) {
        let mut w = 0usize;
        for r in 0..(self.len as usize) {
            if self.grads[r].1 != 0 {
                self.grads[w] = self.grads[r];
                w += 1;
            }
        }
        self.len = w as u8;
    }

    fn grad_of(&self, id: u16) -> i64 {
        self.grads_slice()
            .iter()
            .find_map(|(k, g)| (*k == id).then_some(*g))
            .unwrap_or(0)
    }

    fn any_foreign_tensor_grad(&self, own_tensor_id: u8) -> Option<u8> {
        for (sid, g) in self.grads_slice() {
            if *g != 0 {
                let tid = (*sid >> 8) as u8;
                if tid != own_tensor_id {
                    return Some(tid);
                }
            }
        }
        None
    }

    fn add(&self, rhs: &Self) -> Self {
        let mut out = *self;
        out.val = self.val.saturating_add(rhs.val);
        out.contig = self.contig.saturating_add(rhs.contig);
        if rhs.len > 0 {
            for &(rk, rg) in rhs.grads_slice() {
                out.push_or_accum(rk, rg);
            }
            out.compact_nonzero();
        }
        out
    }

    fn sub(&self, rhs: &Self) -> Self {
        self.add(&rhs.neg())
    }

    fn neg(&self) -> Self {
        let mut out = *self;
        out.val = self.val.saturating_neg();
        out.contig = self.contig.saturating_neg();
        for slot in &mut out.grads[..(out.len as usize)] {
            slot.1 = slot.1.saturating_neg();
        }
        out
    }

    fn mul(&self, rhs: &Self) -> Self {
        // Product rule: d(u*v) = u*dv + v*du (evaluated at contiguous index coefficients)
        let mut out = Self {
            val: self.val.saturating_mul(rhs.val),
            contig: self.contig.saturating_mul(rhs.contig),
            len: 0,
            grads: [(0, 0); MAX_INLINE_GRADS],
        };
        for &(k, g) in self.grads_slice() {
            out.push_or_accum(k, g.saturating_mul(rhs.contig));
        }
        for &(rk, rg) in rhs.grads_slice() {
            out.push_or_accum(rk, rg.saturating_mul(self.contig));
        }
        out.compact_nonzero();
        out
    }

    fn floor_div(&self, rhs: &Self) -> Self {
        let v = if rhs.val != 0 {
            self.val.div_euclid(rhs.val)
        } else {
            0
        };
        let c = if rhs.contig != 0 {
            self.contig.div_euclid(rhs.contig)
        } else {
            0
        };
        let mut out = Self::constant(0);
        out.val = v;
        out.contig = c;
        if rhs.len == 0 && rhs.contig != 0 {
            for &(k, g) in self.grads_slice() {
                let q = g / rhs.contig;
                if q != 0 {
                    out.push_or_accum(k, q);
                }
            }
        }
        out
    }

    fn rem(&self, rhs: &Self) -> Self {
        let v = if rhs.val != 0 {
            self.val.rem_euclid(rhs.val)
        } else {
            0
        };
        let c = if rhs.contig != 0 {
            self.contig.rem_euclid(rhs.contig)
        } else {
            0
        };
        let mut out = Self::constant(0);
        out.val = v;
        out.contig = c;
        out
    }
}

/// How sure the evaluator is of a tensor's number of dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RankFact {
    /// The source or the operator definition fixes it.
    Known,
    /// An `if` with an unknown condition bound two known ranks: this value's, and `other` on the
    /// other path. `depth` is the nesting of unknown branches where the two paths joined.
    PerPath { other: usize, depth: usize },
    /// Taken from use only: a lower bound, or 2 for an annotated tensor.
    Guess,
}

impl RankFact {
    fn known_if(known: bool) -> Self {
        if known {
            Self::Known
        } else {
            Self::Guess
        }
    }

    /// The fact for a view that adds or drops a dimension.
    fn after_dim_change(self) -> Self {
        Self::known_if(self == Self::Known)
    }
}

#[derive(Debug, Clone)]
struct SymTensor {
    name: String,
    tensor_id: u8,
    shape: Vec<DualInt>,
    contig_strides: Vec<i64>,
    strides: Vec<DualInt>,
    buf_numel: i64,
    is_input: bool,
    is_compact_alloc: bool,
    is_contiguous_normalized: bool,
    rank: RankFact,
    value_bound: Option<(SymbolicBoundKind, i64)>,
}

type EnvMap = HashMap<String, Val>;

#[derive(Debug, Clone)]
enum Val {
    Int(DualInt),
    Float(f64),
    Bool(bool),
    Tensor(SymTensor),
    Ptr(SymTensor, DualInt),
    Tuple(Vec<Val>),
    Dict(EnvMap),
    Unknown,
}

#[derive(Debug, Clone, Copy)]
struct CornerMode {
    pid_high: bool,
    lane_high: bool,
    loop_high: bool,
    idx_high: bool,
}

const CORNERS: [CornerMode; 4] = [
    CornerMode {
        pid_high: false,
        lane_high: false,
        loop_high: false,
        idx_high: false,
    },
    CornerMode {
        pid_high: true,
        lane_high: false,
        loop_high: false,
        idx_high: true,
    },
    CornerMode {
        pid_high: false,
        lane_high: true,
        loop_high: true,
        idx_high: true,
    },
    CornerMode {
        pid_high: true,
        lane_high: true,
        loop_high: true,
        idx_high: true,
    },
];

#[derive(Debug, Default, Clone)]
struct StrideAxisObs {
    tensor_name: String,
    op_kind: String,
    sample_idx: i64,
    reached_outer: bool,
    depends_own: bool,
    has_foreign: bool,
}

pub fn verify_triton_python_kernel(
    source: &str,
    raw_lines: &[&str],
    policy: &PreflightPolicy,
    sig_opt: Option<&OperatorSig>,
) -> Vec<LintDiagnostic> {
    let module = parse_python_module(source);
    let mut diags = Vec::new();
    let mut dedup: BTreeSet<(String, usize, String)> = BTreeSet::new();

    if module.jit_funcs.is_empty() {
        super::abstract_domains::verify_python_abstract_domains(
            source, &module, raw_lines, policy, &mut diags, &mut dedup,
        );
        return diags;
    }

    // 1. Check `@triton.jit` bodies for all-masked row softmax `-inf - (-inf) = NaN` hazard (KP47),
    //    masked `tl.load` missing `other=` / sub-16 `tl.dot` tile hazards (KP48), and 4-domain
    //    abstract interpretation (`KP49`–`KP52`).
    check_all_masked_softmax_nan(&module, raw_lines, &mut diags, &mut dedup);
    check_triton_pr_mined_hazards(source, &module, raw_lines, &mut diags, &mut dedup);
    super::abstract_domains::verify_python_abstract_domains(
        source, &module, raw_lines, policy, &mut diags, &mut dedup,
    );

    // 2. Determine host entrypoints (`run`, `BucketVariant*.forward`, `Model.forward`, or top-level wrappers).
    let entries = collect_host_entries(&module);
    if entries.is_empty() {
        return diags;
    }

    let strict_schema = sig_opt.is_some();
    for (cls_opt, entry_fn) in entries {
        let inferred_sig;
        let mut guessed_ranks: BTreeSet<String> = BTreeSet::new();
        let active_sig: &OperatorSig = if let Some(s) = sig_opt {
            s
        } else {
            (inferred_sig, guessed_ranks) = infer_sig_from_host_entry(&entry_fn, &module);
            if inferred_sig.input_names.is_empty() {
                continue;
            }
            &inferred_sig
        };

        // Fast world pruning: DualInt carries BOTH strided `val` AND contiguous `contig` + `grads`
        // simultaneously, so branchless host entries need only 1 world (W1: strided + page-crossing > 64),
        // while branching host entries run W0 (T=13 < 48) + W1 (T=515 >= 48 & > 64)!
        let start_world = if stmts_have_branch(&entry_fn.body) {
            0
        } else {
            1
        };
        let mut stride_obs: BTreeMap<(usize, u8, usize), StrideAxisObs> = BTreeMap::new();
        for world in start_world..NUM_WORLDS {
            let mut ctx = EvalCtx {
                module: &module,
                raw_lines,
                sig: active_sig,
                guessed_ranks: &guessed_ranks,
                strict_schema,
                policy,
                world,
                next_tensor_id: 1,
                call_depth: 0,
                unknown_branch_depth: 0,
                indptr_reads: 0,
                stride_obs: &mut stride_obs,
                diags: &mut diags,
                dedup: &mut dedup,
            };
            ctx.run_entry(cls_opt.as_deref(), &entry_fn);
        }
        for ((line, _tid, axis_m), obs) in stride_obs {
            if obs.reached_outer && !obs.depends_own {
                let sev = if strict_schema || obs.has_foreign {
                    Severity::Error
                } else {
                    Severity::Warning
                };
                let kind_tag = if obs.has_foreign {
                    "cross-tensor-stride-mixup"
                } else {
                    "kernel-stride-invariance-violation"
                };
                let key = format!("stride_inv:{}:{axis_m}", obs.tensor_name);
                if dedup.insert(("KP43".into(), line, key)) {
                    let orig = raw_lines.get(line.saturating_sub(1)).copied().unwrap_or("");
                    diags.push(LintDiagnostic {
                        rule_id: "KP43".into(),
                        severity: sev,
                        line: line.max(1),
                        message: format!(
                            "{kind_tag}: `tl.{}` on `{}` traverses outer axis {axis_m} (`idx_{axis_m}={} >= 1`) with d(offset)/d({}.stride({axis_m})) == 0",
                            obs.op_kind, obs.tensor_name, obs.sample_idx, obs.tensor_name
                        ),
                        excerpt: excerpt_of(orig),
                    });
                }
            }
        }
    }

    diags
}

fn collect_host_entries(module: &PyModule) -> Vec<(Option<String>, PyFunc)> {
    let mut out = Vec::new();
    if let Some(run_fn) = module.funcs.get("run") {
        out.push((None, run_fn.clone()));
        return out;
    }
    let bucket_classes: Vec<&String> = module
        .classes
        .iter()
        .filter(|c| {
            c.starts_with("BucketVariant") && module.methods.contains_key(&format!("{c}.forward"))
        })
        .collect();
    if !bucket_classes.is_empty() {
        for bc in bucket_classes {
            if let Some(mf) = module.methods.get(&format!("{bc}.forward")) {
                out.push((Some(bc.clone()), mf.clone()));
            }
        }
        return out;
    }
    if let Some(mf) = module.methods.get("Model.forward") {
        out.push((Some("Model".into()), mf.clone()));
        return out;
    }
    // Upstream library fallback: `autograd.Function` `.forward` / `.backward` or top-level host functions launching JIT kernels.
    for cls in &module.classes {
        if let Some(mf) = module.methods.get(&format!("{cls}.forward")) {
            out.push((Some(cls.clone()), mf.clone()));
        }
        if let Some(mb) = module.methods.get(&format!("{cls}.backward")) {
            out.push((Some(cls.clone()), mb.clone()));
        }
    }
    for f in module.funcs.values() {
        if stmts_contain_jit_launch(&f.body, &module.jit_funcs) {
            out.push((None, f.clone()));
        }
    }
    out
}

fn stmts_contain_jit_launch(stmts: &[PyStmt], jits: &BTreeMap<String, PyFunc>) -> bool {
    stmts.iter().any(|st| match st {
        PyStmt::Expr { expr, .. } | PyStmt::Assign { value: expr, .. } => {
            expr_contains_jit_launch(expr, jits)
        }
        PyStmt::If {
            then_body,
            else_body,
            ..
        } => stmts_contain_jit_launch(then_body, jits) || stmts_contain_jit_launch(else_body, jits),
        PyStmt::For { body, .. } | PyStmt::While { body, .. } => {
            stmts_contain_jit_launch(body, jits)
        }
        _ => false,
    })
}

fn expr_contains_jit_launch(expr: &PyExpr, jits: &BTreeMap<String, PyFunc>) -> bool {
    match expr {
        PyExpr::Call { func, args, .. } => {
            if let PyExpr::Subscript { base, .. } = func.as_ref() {
                if let PyExpr::Name(nm) = base.as_ref() {
                    if jits.contains_key(nm) {
                        return true;
                    }
                }
            }
            args.iter().any(|a| expr_contains_jit_launch(a, jits))
        }
        _ => false,
    }
}

/// What the host wrapper's own code says about the rank of one parameter.
#[derive(Default)]
struct RankHints {
    /// Length of the first `a, b = x.shape` unpack.
    unpacked: BTreeMap<String, usize>,
    /// Parameters that an unpack on every path fixes: no `*rest` target, and `x` not rebound before.
    proved: BTreeSet<String>,
    /// Parameters with two unpacks of different length.
    conflicting: BTreeSet<String>,
    /// Lower bounds from `.stride(d)`, `.size(d)`, `.shape[d]`, and similar uses.
    at_least: BTreeMap<String, usize>,
    /// Names assigned so far, in source order.
    rebound: BTreeSet<String>,
}

/// Schema-free auto-inference of input tensor ranks from `.shape` tuple unpacks, `.stride(d)`,
/// `.size(d)`, and `empty_like(...)` inside a host wrapper function. The second value names the
/// parameters whose rank is a guess: a lower bound from use, or 2 for an annotated tensor.
fn infer_sig_from_host_entry(
    entry: &PyFunc,
    _module: &PyModule,
) -> (OperatorSig, BTreeSet<String>) {
    let params: Vec<String> = entry
        .params
        .iter()
        .filter(|p| !matches!(p.as_str(), "self" | "cls" | "ctx"))
        .cloned()
        .collect();
    let mut hints = RankHints::default();
    scan_host_rank_hints(&entry.body, &mut hints, true);

    let mut guessed = BTreeSet::new();
    let mut in_names = Vec::new();
    let mut in_shapes = Vec::new();
    let mut in_dtypes = Vec::new();
    for (i, p) in params.iter().enumerate() {
        let def_opt = entry.defaults.get(i).and_then(Option::as_ref);
        if matches!(
            def_opt,
            Some(PyExpr::Int(_) | PyExpr::Float(_) | PyExpr::Bool(_) | PyExpr::Str(_))
        ) {
            continue;
        }
        let rk = hints
            .unpacked
            .get(p)
            .copied()
            .or_else(|| hints.at_least.get(p).copied())
            .or_else(|| entry.tensor_params.contains(p).then_some(2));
        if let Some(r) = rk {
            if !hints.proved.contains(p) || hints.conflicting.contains(p) {
                guessed.insert(p.clone());
            }
            in_names.push(p.clone());
            in_shapes.push((0..r).map(|d| DimSpec::Axis(format!("{p}_d{d}"))).collect());
            let low = p.to_ascii_lowercase();
            let dt = if low.contains("indptr")
                || low.contains("indices")
                || low.contains("seqlens")
                || low.contains("ids")
                || low.contains("mask")
            {
                "int32"
            } else {
                "bfloat16"
            };
            in_dtypes.push(dt.into());
        }
    }
    let sig = OperatorSig {
        name: entry.name.clone(),
        input_names: in_names,
        input_shapes: in_shapes,
        input_dtypes: in_dtypes,
        ..Default::default()
    };
    (sig, guessed)
}

fn scan_host_rank_hints(stmts: &[PyStmt], hints: &mut RankHints, on_every_path: bool) {
    for st in stmts {
        match st {
            PyStmt::Assign { target, value, .. } => {
                if let (AssignTarget::Tuple(elts), PyExpr::Attr { base, attr }) = (target, value) {
                    if attr == "shape" {
                        if let PyExpr::Name(nm) = base.as_ref() {
                            let has_rest = elts.iter().any(|e| e.starts_with('*'));
                            if !has_rest {
                                let first = *hints.unpacked.entry(nm.clone()).or_insert(elts.len());
                                if first != elts.len() {
                                    hints.conflicting.insert(nm.clone());
                                }
                                if on_every_path && !hints.rebound.contains(nm) {
                                    hints.proved.insert(nm.clone());
                                }
                            } else {
                                let e = hints.at_least.entry(nm.clone()).or_insert(0);
                                *e = (*e).max(elts.len() - 1);
                            }
                        }
                    }
                }
                scan_expr_rank_hints(value, &mut hints.at_least);
                match target {
                    AssignTarget::Name(nm) => {
                        hints.rebound.insert(nm.clone());
                    }
                    AssignTarget::Tuple(elts) => hints
                        .rebound
                        .extend(elts.iter().map(|e| e.trim_start_matches('*').to_string())),
                    _ => {}
                }
            }
            PyStmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                scan_expr_rank_hints(cond, &mut hints.at_least);
                scan_host_rank_hints(then_body, hints, false);
                scan_host_rank_hints(else_body, hints, false);
            }
            PyStmt::For { body, iter, .. } => {
                scan_expr_rank_hints(iter, &mut hints.at_least);
                scan_host_rank_hints(body, hints, false);
            }
            PyStmt::Expr { expr, .. }
            | PyStmt::Return {
                value: Some(expr), ..
            } => {
                scan_expr_rank_hints(expr, &mut hints.at_least);
            }
            _ => {}
        }
    }
}

fn scan_expr_rank_hints(expr: &PyExpr, min_rk: &mut BTreeMap<String, usize>) {
    match expr {
        PyExpr::Call {
            func, args, kwargs, ..
        } => {
            if let PyExpr::Attr { base, attr } = func.as_ref() {
                if matches!(attr.as_str(), "stride" | "size") {
                    if let (PyExpr::Name(nm), Some(PyExpr::Int(d))) = (base.as_ref(), args.first())
                    {
                        if *d >= 0 {
                            let e = min_rk.entry(nm.clone()).or_insert(0);
                            *e = (*e).max((*d as usize) + 1);
                        }
                    }
                } else if matches!(attr.as_str(), "empty_like" | "zeros_like" | "ones_like") {
                    if let Some(PyExpr::Name(nm)) = args.first() {
                        let e = min_rk.entry(nm.clone()).or_insert(0);
                        *e = (*e).max(2);
                    }
                } else if matches!(attr.as_str(), "contiguous" | "view" | "reshape" | "dim") {
                    if let PyExpr::Name(nm) = base.as_ref() {
                        let e = min_rk.entry(nm.clone()).or_insert(0);
                        *e = (*e).max(2);
                    }
                } else if attr == "numel" {
                    if let PyExpr::Name(nm) = base.as_ref() {
                        let e = min_rk.entry(nm.clone()).or_insert(0);
                        *e = (*e).max(1);
                    }
                }
                scan_expr_rank_hints(base, min_rk);
            }
            for a in args {
                scan_expr_rank_hints(a, min_rk);
            }
            for (_, v) in kwargs {
                scan_expr_rank_hints(v, min_rk);
            }
        }
        PyExpr::Subscript { base, index } => {
            if let (PyExpr::Attr { base: tb, attr }, PyExpr::Int(d)) =
                (base.as_ref(), index.as_ref())
            {
                if attr == "shape" && *d >= 0 {
                    if let PyExpr::Name(nm) = tb.as_ref() {
                        let e = min_rk.entry(nm.clone()).or_insert(0);
                        *e = (*e).max((*d as usize) + 1);
                    }
                }
            }
            scan_expr_rank_hints(base, min_rk);
            scan_expr_rank_hints(index, min_rk);
        }
        PyExpr::BinOp { left, right, .. } => {
            scan_expr_rank_hints(left, min_rk);
            scan_expr_rank_hints(right, min_rk);
        }
        PyExpr::Attr { base, attr } => {
            if matches!(attr.as_str(), "ndim" | "dtype" | "device" | "shape") {
                if let PyExpr::Name(nm) = base.as_ref() {
                    let e = min_rk.entry(nm.clone()).or_insert(0);
                    *e = (*e).max(if attr == "shape" { 2 } else { 1 });
                }
            }
            scan_expr_rank_hints(base, min_rk);
        }
        PyExpr::Unary { expr: base, .. } => {
            scan_expr_rank_hints(base, min_rk);
        }
        PyExpr::Tuple(elts) => {
            for e in elts {
                scan_expr_rank_hints(e, min_rk);
            }
        }
        PyExpr::IfExp {
            cond,
            then_expr,
            else_expr,
        } => {
            scan_expr_rank_hints(cond, min_rk);
            scan_expr_rank_hints(then_expr, min_rk);
            scan_expr_rank_hints(else_expr, min_rk);
        }
        _ => {}
    }
}

struct EvalCtx<'a> {
    module: &'a PyModule,
    raw_lines: &'a [&'a str],
    sig: &'a OperatorSig,
    /// Parameters of a schema-free entry whose rank is a guess from their use.
    guessed_ranks: &'a BTreeSet<String>,
    strict_schema: bool,
    policy: &'a PreflightPolicy,
    world: usize,
    next_tensor_id: u8,
    call_depth: usize,
    /// How many `if`s with an unknown condition enclose the current statement.
    unknown_branch_depth: usize,
    indptr_reads: usize,
    stride_obs: &'a mut BTreeMap<(usize, u8, usize), StrideAxisObs>,
    diags: &'a mut Vec<LintDiagnostic>,
    dedup: &'a mut BTreeSet<(String, usize, String)>,
}

impl<'a> EvalCtx<'a> {
    fn emit(
        &mut self,
        rule_id: &str,
        severity: Severity,
        line: usize,
        key: String,
        message: String,
    ) {
        if self.dedup.insert((rule_id.to_string(), line, key)) {
            let orig = self
                .raw_lines
                .get(line.saturating_sub(1))
                .copied()
                .unwrap_or("");
            self.diags.push(LintDiagnostic {
                rule_id: rule_id.into(),
                severity,
                line: line.max(1),
                message,
                excerpt: excerpt_of(orig),
            });
        }
    }

    fn axis_value(&self, name: &str, axis_map: &mut BTreeMap<String, i64>) -> i64 {
        if let Some(&v) = axis_map.get(name) {
            return v;
        }
        let w = self.world;
        // 2 dual-number shape worlds (each simultaneously carrying contiguous `contig` + strided `val`):
        //   W0: small single-split (<48) & medium [48..64] `splits == 1` branch (`T=53` when `num_tokens`, `13` otherwise)
        //   W1: page-crossing (>64, multi-split `T=515`) with distinct non-contiguous outer strides per tensor
        let batch_tbl = [3, 3];
        let tok_tbl = [53, 515];
        let h_tbl = [8, 16];
        let hkv_tbl = [2, 4];
        let dim_tbl = [64, 128];
        let pages_tbl = [6, 19];

        let low = name.to_ascii_lowercase();
        let val = if low == "len_indptr" {
            batch_tbl[w] + 1
        } else if low.contains("batch") || name == "B" {
            batch_tbl[w]
        } else if low.contains("page") {
            pages_tbl[w]
        } else if low.contains("kv_indices") {
            pages_tbl[w] - 2
        } else if low.contains("kv_head") || name == "H_kv" || low == "num_q_heads" {
            hkv_tbl[w]
        } else if low.contains("head") || matches!(name, "H" | "H_q") {
            h_tbl[w]
        } else if low.contains("token")
            || low.contains("seq")
            || low.contains("total_q")
            || low.contains("total_kv")
            || matches!(name, "T" | "S" | "L" | "M")
        {
            tok_tbl[w]
        } else if low.contains("dim") || matches!(name, "D" | "K" | "V" | "N") {
            dim_tbl[w]
        } else {
            [37, 65][w]
        };
        axis_map.insert(name.to_string(), val);
        val
    }

    fn resolve_dim(&self, d: &DimSpec, axis_map: &mut BTreeMap<String, i64>) -> i64 {
        match d {
            DimSpec::Const(v) => *v,
            DimSpec::Axis(nm) => self.axis_value(nm, axis_map),
            DimSpec::Mul(a, b) => self
                .resolve_dim(a, axis_map)
                .saturating_mul(self.resolve_dim(b, axis_map)),
        }
    }

    fn run_entry(&mut self, cls_opt: Option<&str>, entry: &PyFunc) {
        let mut axis_map: BTreeMap<String, i64> = BTreeMap::new();
        let strided_world = self.world >= 1;
        let axis0_only_strided = false;

        let mut entry_vals: Vec<Val> = Vec::new();
        for (idx, ((nm, shp_spec), dt)) in self
            .sig
            .input_names
            .iter()
            .zip(self.sig.input_shapes.iter())
            .zip(self.sig.input_dtypes.iter())
            .enumerate()
        {
            let tid = self.next_tensor_id;
            self.next_tensor_id = self.next_tensor_id.saturating_add(1);
            let raw_shp: Vec<i64> = shp_spec
                .iter()
                .map(|d| self.resolve_dim(d, &mut axis_map))
                .collect();
            let c_st = make_contig_strides(&raw_shp);
            let r = raw_shp.len();
            let is_float = !dt.contains("int") && !dt.contains("bool");

            let mut strides = vec![DualInt::constant(1); r];
            let strided_1d_index =
                !self.strict_schema && r == 1 && (nm.contains("index") || nm.contains("idx"));
            if strided_1d_index {
                let s_val = if strided_world { 2 } else { 1 };
                let sid = (tid as u16) << 8;
                strides[0] = DualInt::stride_var(sid, s_val, 1);
            } else if !self.strict_schema && r >= 2 {
                // Forward-mode dual tangent `1 + 1*eps_{r-1}`: zero concrete buffer inflation (`s_val=1`),
                // exact derivative tracking `d(offset)/d(stride_{r-1})` for non-unit-strided last axes (`.T`).
                let sid_last = ((tid as u16) << 8) | ((r - 1) as u16 & 0xff);
                strides[r - 1] = DualInt::stride_var(sid_last, 1, 1);
            }
            let track_outer_strides = is_float || (!self.strict_schema && r >= 2);
            for m in (0..r.saturating_sub(1)).rev() {
                let min_pitch = raw_shp[m + 1].saturating_mul(strides[m + 1].val);
                let c_pitch = c_st[m];
                if track_outer_strides && (m == 0 || !axis0_only_strided) {
                    let mult = if self.world == 3 { 3 } else { 2 };
                    let pad = 7 * (tid as i64) + 3 * (m as i64 + 1);
                    let s_val = if strided_world {
                        min_pitch.saturating_mul(mult).saturating_add(pad)
                    } else {
                        min_pitch
                    };
                    let sid = ((tid as u16) << 8) | (m as u16 & 0xff);
                    strides[m] = DualInt::stride_var(sid, s_val, c_pitch);
                } else {
                    strides[m] = DualInt::constant(min_pitch);
                }
            }
            let buf_numel = if r == 0 {
                1
            } else {
                raw_shp
                    .iter()
                    .zip(strides.iter())
                    .fold(1i64, |acc, (&dim, st)| {
                        acc.saturating_add((dim.max(1) - 1).saturating_mul(st.val))
                    })
            };
            let vb = self.sig.value_bounds.get(&idx).map(|(bk, ax_d, mult)| {
                let ub = self.resolve_dim(ax_d, &mut axis_map).saturating_mul(*mult);
                (*bk, ub)
            });

            entry_vals.push(Val::Tensor(SymTensor {
                name: nm.clone(),
                tensor_id: tid,
                shape: raw_shp.into_iter().map(DualInt::constant).collect(),
                contig_strides: c_st,
                strides,
                buf_numel,
                is_input: true,
                is_compact_alloc: false,
                is_contiguous_normalized: entry.has_input_guard
                    || (!strided_1d_index && (r <= 1 || !track_outer_strides)),
                rank: RankFact::known_if(!self.guessed_ranks.contains(nm)),
                value_bound: vb,
            }));
        }

        if self.sig.destination_passing_style {
            for (onm, oshp_spec) in self
                .sig
                .output_names
                .iter()
                .zip(self.sig.output_shapes.iter())
            {
                let tid = self.next_tensor_id;
                self.next_tensor_id = self.next_tensor_id.saturating_add(1);
                let raw_shp: Vec<i64> = oshp_spec
                    .iter()
                    .map(|d| self.resolve_dim(d, &mut axis_map))
                    .collect();
                let c_st = make_contig_strides(&raw_shp);
                let numel = prod_i64(&raw_shp);
                entry_vals.push(Val::Tensor(SymTensor {
                    name: onm.clone(),
                    tensor_id: tid,
                    shape: raw_shp.into_iter().map(DualInt::constant).collect(),
                    strides: c_st.iter().copied().map(DualInt::constant).collect(),
                    contig_strides: c_st,
                    buf_numel: numel,
                    is_input: false,
                    is_compact_alloc: true,
                    is_contiguous_normalized: true,
                    rank: RankFact::Known,
                    value_bound: None,
                }));
            }
        }

        let mut env: EnvMap = self
            .module
            .global_consts
            .iter()
            .map(|(k, v)| (k.clone(), Val::Int(DualInt::constant(*v))))
            .collect();

        if let Some(cls_nm) = cls_opt {
            self.bind_class_init_defaults(cls_nm, &mut env);
        }
        bind_params(
            entry,
            &entry_vals,
            &EnvMap::new(),
            &self.module.global_consts,
            &mut env,
        );
        let check_ret = self.strict_schema && !self.sig.destination_passing_style;
        let _ = self.exec_host_block(&entry.body, &mut env, 0, check_ret);
    }

    fn bind_class_init_defaults(&self, cls_nm: &str, env: &mut EnvMap) {
        let Some(init_fn) = self.module.methods.get(&format!("{cls_nm}.__init__")) else {
            return;
        };
        let mut init_consts = self.module.global_consts.clone();
        for (p, def_opt) in init_fn.params.iter().zip(init_fn.defaults.iter()) {
            if let Some(expr) = def_opt {
                if let Some(iv) = eval_const_i64(expr, &init_consts) {
                    init_consts.insert(p.clone(), iv);
                }
            }
        }
        for st in &init_fn.body {
            if let PyStmt::Assign {
                target: AssignTarget::SelfAttr(attr),
                value,
                ..
            } = st
            {
                if let Some(iv) = eval_const_i64(value, &init_consts) {
                    env.insert(format!("self.{attr}"), Val::Int(DualInt::constant(iv)));
                } else if let PyExpr::Bool(b) = value {
                    env.insert(format!("self.{attr}"), Val::Bool(*b));
                }
            }
        }
    }

    fn exec_host_block(
        &mut self,
        stmts: &[PyStmt],
        env: &mut EnvMap,
        depth: usize,
        check_returns: bool,
    ) -> bool {
        if depth > 7 {
            return false;
        }
        for st in stmts {
            match st {
                PyStmt::Raise { .. } => return true,
                PyStmt::Return { line, value } => {
                    if check_returns {
                        if let Some(vexpr) = value {
                            let rv = self.eval_host_expr(vexpr, env, *line);
                            self.check_host_return(&rv, *line);
                        }
                    }
                    return true;
                }
                PyStmt::Assert {
                    line,
                    raw_test,
                    test,
                } => {
                    if raw_test.contains("is_contiguous()") && self.strict_schema {
                        self.check_host_assert_contig(test, env, *line);
                    }
                }
                PyStmt::Assign {
                    line,
                    target,
                    value,
                } => {
                    let val = self.eval_host_expr(value, env, *line);
                    apply_assign(target, val, env);
                }
                PyStmt::AugAssign {
                    line,
                    target,
                    op,
                    value,
                } => {
                    let cur = env.get(target).cloned().unwrap_or(Val::Unknown);
                    let rhs = self.eval_host_expr(value, env, *line);
                    env.insert(target.clone(), apply_binop(*op, &cur, &rhs));
                }
                PyStmt::While { line, cond, body } => {
                    for _ in 0..8 {
                        if matches!(self.eval_host_expr(cond, env, *line), Val::Bool(false)) {
                            break;
                        }
                        if self.exec_host_block(body, env, depth + 1, check_returns) {
                            return true;
                        }
                    }
                }
                PyStmt::For {
                    line,
                    var,
                    iter: _,
                    body,
                } => {
                    // Any scalar integer accumulator reassigned inside a host loop (e.g. `max_q = max(...)`)
                    // can take positive dynamic values > 0 rather than staying stuck at initial 0.
                    widen_host_loop_accumulators(body, env);
                    env.insert(var.clone(), Val::Int(DualInt::constant(0)));
                    let _ = self.exec_host_block(body, env, depth + 1, check_returns);
                    let _ = line;
                }
                PyStmt::If {
                    line,
                    cond,
                    then_body,
                    else_body,
                } => {
                    // Handle `if not x.is_contiguous(): x = x.contiguous()` idiom cleanly!
                    match self.eval_host_expr(cond, env, *line) {
                        Val::Bool(true) => {
                            if self.exec_host_block(then_body, env, depth + 1, check_returns) {
                                return true;
                            }
                        }
                        Val::Bool(false) => {
                            if self.exec_host_block(else_body, env, depth + 1, check_returns) {
                                return true;
                            }
                        }
                        _ => {
                            let then_raises =
                                matches!(then_body.last(), Some(PyStmt::Raise { .. }));
                            let else_raises =
                                matches!(else_body.last(), Some(PyStmt::Raise { .. }));
                            if then_raises && !else_raises {
                                if self.exec_host_block(else_body, env, depth + 1, check_returns) {
                                    return true;
                                }
                            } else if else_raises && !then_raises {
                                if self.exec_host_block(then_body, env, depth + 1, check_returns) {
                                    return true;
                                }
                            } else {
                                let mut env_else = env.clone();
                                self.unknown_branch_depth += 1;
                                let then_left =
                                    self.exec_host_block(then_body, env, depth + 1, check_returns);
                                let else_left = self.exec_host_block(
                                    else_body,
                                    &mut env_else,
                                    depth + 1,
                                    check_returns,
                                );
                                self.unknown_branch_depth -= 1;
                                match (then_left, else_left) {
                                    (true, true) => return true,
                                    (true, false) => *env = env_else,
                                    (false, true) => {}
                                    (false, false) => {
                                        join_path_ranks(env, &env_else, self.unknown_branch_depth)
                                    }
                                }
                            }
                        }
                    }
                }
                PyStmt::Expr { line, expr } => {
                    let _ = self.eval_host_expr(expr, env, *line);
                }
            }
        }
        false
    }

    fn check_host_assert_contig(&mut self, expr: &PyExpr, env: &mut EnvMap, line: usize) {
        if let PyExpr::Call { func, .. } = expr {
            if let PyExpr::Attr { base, attr } = func.as_ref() {
                if attr == "is_contiguous" {
                    if let Val::Tensor(t) = self.eval_host_expr(base, env, line) {
                        if t.is_input && !t.is_contiguous_normalized && t.shape.len() >= 2 {
                            self.emit(
                                "KP41",
                                Severity::Error,
                                line,
                                format!("reject_strided:{}", t.name),
                                format!(
                                    "host-rejects-strided-view: `assert {}.is_contiguous()` rejects legal non-contiguous strided input views",
                                    t.name
                                ),
                            );
                        }
                    }
                }
            }
        }
    }

    fn check_host_return(&mut self, ret: &Val, line: usize) {
        if self.sig.output_shapes.is_empty() {
            return;
        }
        let items: Vec<&Val> = match ret {
            Val::Tuple(elts) => elts.iter().collect(),
            other => vec![other],
        };
        if items.len() != self.sig.output_shapes.len() {
            return;
        }
        for (idx, (it, exp)) in items.iter().zip(self.sig.output_shapes.iter()).enumerate() {
            if let Val::Tensor(t) = it {
                if t.rank == RankFact::Known && !exp.is_empty() && t.shape.len() != exp.len() {
                    self.emit(
                        "KP41",
                        Severity::Error,
                        line,
                        format!("rank_mismatch:{idx}:{}", t.shape.len()),
                        format!(
                            "host-output-rank-mismatch: output[{idx}] (`{}`) has rank {}, operator specification requires rank {}",
                            t.name,
                            t.shape.len(),
                            exp.len()
                        ),
                    );
                }
            }
        }
    }

    fn eval_host_expr(&mut self, expr: &PyExpr, env: &mut EnvMap, line: usize) -> Val {
        match expr {
            PyExpr::Int(v) => Val::Int(DualInt::constant(*v)),
            PyExpr::Float(f) => Val::Float(*f),
            PyExpr::Bool(b) => Val::Bool(*b),
            PyExpr::Str(_) | PyExpr::NoneLit | PyExpr::Slice { .. } => Val::Unknown,
            PyExpr::Name(nm) => env.get(nm).cloned().unwrap_or(Val::Unknown),
            PyExpr::Tuple(elts) => Val::Tuple(
                elts.iter()
                    .map(|e| self.eval_host_expr(e, env, line))
                    .collect(),
            ),
            PyExpr::Dict(pairs) => {
                let mut m = EnvMap::new();
                for (k, v) in pairs {
                    if let PyExpr::Str(ks) = k {
                        m.insert(ks.clone(), self.eval_host_expr(v, env, line));
                    }
                }
                Val::Dict(m)
            }
            PyExpr::Lambda { body } => self.eval_host_expr(body, env, line),
            PyExpr::Attr { base, attr } => {
                if let PyExpr::Name(n) = base.as_ref() {
                    if n == "self" {
                        return env
                            .get(&format!("self.{attr}"))
                            .cloned()
                            .unwrap_or(Val::Unknown);
                    }
                }
                let bv = self.eval_host_expr(base, env, line);
                if attr == "is_cuda" {
                    return Val::Bool(true);
                }
                if let Val::Tensor(t) = bv {
                    match attr.as_str() {
                        "shape" => {
                            return Val::Tuple(t.shape.into_iter().map(Val::Int).collect());
                        }
                        "ndim" | "dim" => {
                            return Val::Int(DualInt::constant(t.shape.len() as i64));
                        }
                        "T" if t.shape.len() == 2 => {
                            let c0 = t.shape[0].val;
                            return Val::Tensor(SymTensor {
                                name: format!("{}.T", t.name),
                                tensor_id: t.tensor_id,
                                shape: vec![t.shape[1], t.shape[0]],
                                contig_strides: vec![c0, 1],
                                strides: vec![t.strides[1], t.strides[0]],
                                buf_numel: t.buf_numel,
                                is_input: t.is_input,
                                is_compact_alloc: t.is_compact_alloc,
                                is_contiguous_normalized: false,
                                rank: t.rank.after_dim_change(),
                                value_bound: t.value_bound,
                            });
                        }
                        _ => {}
                    }
                }
                Val::Unknown
            }
            PyExpr::Subscript { base, index } => {
                let bv = self.eval_host_expr(base, env, line);
                if let PyExpr::Slice { lower, upper } = index.as_ref() {
                    if let Val::Tuple(elts) = bv {
                        let Ok(len) = i64::try_from(elts.len()) else {
                            return Val::Unknown;
                        };
                        let from_end = |v: i64| if v < 0 { len + v } else { v }.clamp(0, len);
                        let lo = lower
                            .as_ref()
                            .and_then(|e| val_as_i64(&self.eval_host_expr(e, env, line)))
                            .map_or(0, from_end) as usize;
                        let hi = upper
                            .as_ref()
                            .and_then(|e| val_as_i64(&self.eval_host_expr(e, env, line)))
                            .map_or(len, from_end) as usize;
                        if lo <= hi && lo <= elts.len() {
                            return Val::Tuple(elts[lo..hi].to_vec());
                        }
                    }
                    return Val::Unknown;
                }
                let iv = self.eval_host_expr(index, env, line);
                match (bv, iv) {
                    (Val::Tuple(elts), Val::Int(d)) => {
                        let n = elts.len() as i64;
                        let idx = if d.val < 0 { n + d.val } else { d.val };
                        if idx >= 0 && (idx as usize) < elts.len() {
                            return elts[idx as usize].clone();
                        }
                    }
                    (Val::Dict(m), _) => {
                        if let PyExpr::Str(s) = index.as_ref() {
                            if let Some(v) = m.get(s) {
                                return v.clone();
                            }
                        }
                    }
                    (Val::Tensor(t), Val::Int(_)) if t.shape.len() == 1 => {
                        if let Some((bk, ub)) = t.value_bound {
                            let sample = match bk {
                                SymbolicBoundKind::IndptrLe => {
                                    // Alternate 0, ub so `beg = indptr[b]; end = indptr[b+1]` yields `end - beg = ub > 0`.
                                    let step = self.indptr_reads;
                                    self.indptr_reads = self.indptr_reads.wrapping_add(1);
                                    if step.is_multiple_of(2) {
                                        0
                                    } else {
                                        ub
                                    }
                                }
                                _ => (ub - 1).max(0),
                            };
                            return Val::Int(DualInt::constant(sample));
                        }
                    }
                    _ => {}
                }
                Val::Unknown
            }
            PyExpr::Unary { op, expr: sub } => {
                let sv = self.eval_host_expr(sub, env, line);
                match (op, sv) {
                    (UnaryOp::Neg, Val::Int(d)) => Val::Int(d.neg()),
                    (UnaryOp::Neg, Val::Float(f)) => Val::Float(-f),
                    (UnaryOp::Not, Val::Bool(b)) => Val::Bool(!b),
                    (UnaryOp::Not, Val::Tensor(_)) => Val::Bool(false),
                    _ => Val::Unknown,
                }
            }
            PyExpr::BinOp { op, left, right } => {
                // Device type comparison idiom (`x.device.type == 'cuda'`)
                if matches!(op, BinOp::Eq | BinOp::NotEq) {
                    if let PyExpr::Str(s) = right.as_ref() {
                        if matches!(s.as_str(), "cuda" | "cpu") {
                            let is_cuda = s == "cuda";
                            return Val::Bool(if *op == BinOp::Eq { is_cuda } else { !is_cuda });
                        }
                    }
                }
                let lv = self.eval_host_expr(left, env, line);
                let rv = self.eval_host_expr(right, env, line);
                apply_binop(*op, &lv, &rv)
            }
            PyExpr::IfExp {
                cond,
                then_expr,
                else_expr,
            } => match self.eval_host_expr(cond, env, line) {
                Val::Bool(true) | Val::Tensor(_) => self.eval_host_expr(then_expr, env, line),
                Val::Bool(false) => self.eval_host_expr(else_expr, env, line),
                _ => {
                    self.unknown_branch_depth += 1;
                    let tv = self.eval_host_expr(then_expr, env, line);
                    let ev = self.eval_host_expr(else_expr, env, line);
                    self.unknown_branch_depth -= 1;
                    match (&tv, &ev) {
                        (Val::Tensor(t1), Val::Tensor(t2)) if t1.shape.len() != t2.shape.len() => {
                            Val::Unknown
                        }
                        _ => tv,
                    }
                }
            },
            PyExpr::Call {
                func,
                args,
                kwargs,
                starred_mask,
            } => self.eval_host_call(func, args, kwargs, *starred_mask, env, line),
        }
    }

    fn eval_host_call(
        &mut self,
        func: &PyExpr,
        args: &[PyExpr],
        kwargs: &[(Option<String>, PyExpr)],
        starred_mask: u64,
        env: &mut EnvMap,
        line: usize,
    ) -> Val {
        // 1. Triton JIT launch: `kernel[grid](*args, **kwargs)`
        if let PyExpr::Subscript { base, index } = func {
            if let PyExpr::Name(kname) = base.as_ref() {
                if let Some(kfn) = self.module.jit_funcs.get(kname).cloned() {
                    let (pos_vals, kw_vals) =
                        self.unpack_call_vals(args, kwargs, starred_mask, env, line);
                    let grid_val =
                        self.eval_grid_with_meta(index, &kfn, &pos_vals, &kw_vals, env, line);
                    self.verify_jit_launch(&kfn, &grid_val, &pos_vals, &kw_vals, line);
                    return Val::Unknown;
                }
            }
        }

        let (pos_vals, kw_vals) = self.unpack_call_vals(args, kwargs, starred_mask, env, line);

        // 2. Direct function call
        if let PyExpr::Name(fname) = func {
            match fname.as_str() {
                "int" | "float" => {
                    return pos_vals.into_iter().next().unwrap_or(Val::Unknown);
                }
                "len" => {
                    if let Some(Val::Tuple(elts)) = pos_vals.first() {
                        return Val::Int(DualInt::constant(elts.len() as i64));
                    }
                    if let Some(Val::Tensor(t)) = pos_vals.first() {
                        if let Some(&d0) = t.shape.first() {
                            return Val::Int(d0);
                        }
                    }
                }
                "min" | "max" if pos_vals.len() >= 2 => {
                    let ints: Vec<DualInt> = pos_vals
                        .iter()
                        .filter_map(|v| match v {
                            Val::Int(d) => Some(*d),
                            _ => None,
                        })
                        .collect();
                    if ints.len() == pos_vals.len() {
                        let mut acc = ints[0];
                        for x in ints.into_iter().skip(1) {
                            if (fname == "min" && x.val < acc.val)
                                || (fname == "max" && x.val > acc.val)
                            {
                                acc = x;
                            }
                        }
                        return Val::Int(acc);
                    }
                }
                _ => {
                    if self.call_depth < 4 {
                        if let Some(hfn) = self.module.funcs.get(fname).cloned() {
                            self.call_depth += 1;
                            let mut sub_env: EnvMap = self
                                .module
                                .global_consts
                                .iter()
                                .map(|(k, v)| (k.clone(), Val::Int(DualInt::constant(*v))))
                                .collect();
                            bind_params(
                                &hfn,
                                &pos_vals,
                                &kw_vals,
                                &self.module.global_consts,
                                &mut sub_env,
                            );
                            let cur_d = self.call_depth;
                            let _ = self.exec_host_block(&hfn.body, &mut sub_env, cur_d, false);
                            let ret = self.eval_helper_return(&hfn.body, &mut sub_env);
                            self.call_depth -= 1;
                            return ret;
                        }
                    }
                }
            }
            return Val::Unknown;
        }

        // 3. Attribute method call
        if let PyExpr::Attr { base, attr } = func {
            if let PyExpr::Name(mod_nm) = base.as_ref() {
                if mod_nm == "torch" {
                    let size_kw = kwargs.iter().find(|(k, _)| k.as_deref() == Some("size"));
                    let rank_known = match size_kw {
                        Some((_, e)) => {
                            let v = kw_vals.get("size").cloned().unwrap_or(Val::Unknown);
                            self.shape_length_known(std::slice::from_ref(e), 0, &[v], env)
                        }
                        None if attr == "full" => self.shape_length_known(
                            args.get(..1).unwrap_or_default(),
                            starred_mask & 1,
                            &pos_vals,
                            env,
                        ),
                        None => self.shape_length_known(args, starred_mask, &pos_vals, env),
                    };
                    return self.eval_torch_alloc_call(attr, &pos_vals, &kw_vals, rank_known, line);
                }
                if mod_nm == "triton" {
                    if attr == "cdiv" && pos_vals.len() == 2 {
                        if let (Val::Int(a), Val::Int(b)) = (&pos_vals[0], &pos_vals[1]) {
                            let one = DualInt::constant(1);
                            return Val::Int(a.add(&b.sub(&one)).floor_div(b));
                        }
                    } else if attr == "next_power_of_2" && !pos_vals.is_empty() {
                        if let Val::Int(a) = &pos_vals[0] {
                            let mut p = 1i64;
                            while p < a.val.max(1) && p < (1 << 30) {
                                p <<= 1;
                            }
                            return Val::Int(DualInt::constant(p));
                        }
                    }
                    return Val::Unknown;
                }
                if mod_nm == "math" && attr == "ceil" && !pos_vals.is_empty() {
                    if let Val::Float(f) = pos_vals[0] {
                        return Val::Int(DualInt::constant(f.ceil() as i64));
                    }
                    return pos_vals[0].clone();
                }
            }

            let recv = self.eval_host_expr(base, env, line);
            if let Val::Int(d) = &recv {
                if attr == "item" {
                    return Val::Int(*d);
                }
                if attr == "bit_length" {
                    let v = d.val.max(0) as u64;
                    let bits = (64 - v.leading_zeros()) as i64;
                    return Val::Int(DualInt::constant(bits));
                }
            }
            if let Val::Tensor(t) = recv {
                // `x.view(torch.uint8)` and `x.view(y.dtype)` reinterpret the elements: same rank.
                if attr == "view" && matches!(args, [a] if is_dtype_expr(a)) {
                    return Val::Tensor(t);
                }
                let rank_known = self.shape_length_known(args, starred_mask, &pos_vals, env);
                return self.eval_tensor_method(t, attr, &pos_vals, rank_known, line);
            }
        }
        Val::Unknown
    }

    /// Can the number of dimensions in these shape arguments be read from the source? Yes for
    /// `empty(n, m)`, `empty((n, m))` and `empty(x.shape)` with a proven `x`; no for a starred
    /// argument, for a slice, and for a bare name that may hold a whole shape.
    fn shape_length_known(
        &self,
        args: &[PyExpr],
        starred_mask: u64,
        pos_vals: &[Val],
        env: &EnvMap,
    ) -> bool {
        if starred_mask != 0 {
            return false;
        }
        let ([arg], Some(val)) = (args, pos_vals.first()) else {
            return args.len() >= 2;
        };
        if let PyExpr::Tuple(elts) = arg {
            return !elts.iter().any(is_starred_element);
        }
        match val {
            Val::Int(_) => true,
            Val::Tuple(_) if self.strict_schema => true,
            Val::Tuple(_) => {
                let shape_of = match arg {
                    PyExpr::Attr { base, attr } if attr == "shape" => Some(base),
                    PyExpr::Call { func, args, .. } if args.is_empty() => match func.as_ref() {
                        PyExpr::Attr { base, attr } if attr == "size" => Some(base),
                        _ => None,
                    },
                    _ => None,
                };
                matches!(
                    shape_of.map(|b| b.as_ref()),
                    Some(PyExpr::Name(nm))
                        if matches!(env.get(nm), Some(Val::Tensor(t)) if t.rank == RankFact::Known)
                )
            }
            _ => false,
        }
    }

    fn eval_tensor_method(
        &mut self,
        t: SymTensor,
        attr: &str,
        pos_vals: &[Val],
        rank_known: bool,
        line: usize,
    ) -> Val {
        match attr {
            "is_contiguous" => Val::Bool(t.is_contiguous_normalized),
            "dim" | "ndimension" => Val::Int(DualInt::constant(t.shape.len() as i64)),
            "numel" => {
                let raw: Vec<i64> = t.shape.iter().map(|d| d.val).collect();
                Val::Int(DualInt::constant(prod_i64(&raw)))
            }
            "item" => {
                if let Some((bk, ub)) = t.value_bound {
                    let v = match bk {
                        SymbolicBoundKind::IndptrLe => ub,
                        _ => (ub - 1).max(0),
                    };
                    return Val::Int(DualInt::constant(v));
                }
                Val::Unknown
            }
            "stride" => {
                if pos_vals.is_empty() {
                    return Val::Tuple(t.strides.into_iter().map(Val::Int).collect());
                }
                if let Some(d) = val_as_i64(&pos_vals[0]) {
                    let rk = t.shape.len() as i64;
                    let out_of_range = |rank: i64| d >= rank || d < -rank;
                    let failing_rank = match t.rank {
                        RankFact::Guess => None,
                        RankFact::Known => Some(rk).filter(|&r| out_of_range(r)),
                        // Under a further unknown condition the read may be guarded by the same
                        // test that chose the rank, so only an unguarded read is a defect.
                        RankFact::PerPath { depth, .. } if self.unknown_branch_depth > depth => {
                            None
                        }
                        RankFact::PerPath { other, .. } => {
                            let other = i64::try_from(other).unwrap_or(rk);
                            [rk, other].into_iter().find(|&r| out_of_range(r))
                        }
                    };
                    if let Some(bad) = failing_rank {
                        self.emit(
                            "KP41",
                            Severity::Error,
                            line,
                            format!("stride_oob:{}:{d}", t.name),
                            format!(
                                "host-stride-dim-oob: `{}.stride({d})` out of range for {bad}D tensor on reachable host branch",
                                t.name
                            ),
                        );
                        return Val::Int(DualInt::constant(1));
                    }
                    if out_of_range(rk) {
                        return Val::Unknown;
                    }
                    let idx = if d < 0 { rk + d } else { d };
                    return Val::Int(t.strides[idx as usize]);
                }
                Val::Unknown
            }
            "size" => {
                if pos_vals.is_empty() {
                    return Val::Tuple(t.shape.into_iter().map(Val::Int).collect());
                }
                if let Some(d) = val_as_i64(&pos_vals[0]) {
                    let rk = t.shape.len() as i64;
                    let idx = if d < 0 { rk + d } else { d };
                    if idx >= 0 && idx < rk {
                        return Val::Int(t.shape[idx as usize]);
                    }
                }
                Val::Unknown
            }
            "contiguous" | "clone" => {
                let raw: Vec<i64> = t.shape.iter().map(|d| d.val).collect();
                let c_st = make_contig_strides(&raw);
                Val::Tensor(SymTensor {
                    name: t.name,
                    tensor_id: t.tensor_id,
                    shape: t.shape,
                    strides: c_st.iter().copied().map(DualInt::constant).collect(),
                    contig_strides: c_st,
                    buf_numel: prod_i64(&raw),
                    is_input: t.is_input,
                    is_compact_alloc: true,
                    is_contiguous_normalized: true,
                    rank: t.rank,
                    value_bound: t.value_bound,
                })
            }
            "to" | "cuda" | "cpu" | "bfloat16" | "half" | "float" | "double" | "int" | "long" => {
                Val::Tensor(t)
            }
            "squeeze" => {
                if let Some(d) = pos_vals.first().and_then(val_as_i64) {
                    let rk = t.shape.len() as i64;
                    let idx = if d < 0 { rk + d } else { d };
                    if idx >= 0 && idx < rk {
                        let u = idx as usize;
                        let nshp: Vec<DualInt> = t
                            .shape
                            .iter()
                            .enumerate()
                            .filter_map(|(i, &x)| (i != u).then_some(x))
                            .collect();
                        let nst: Vec<DualInt> = t
                            .strides
                            .iter()
                            .enumerate()
                            .filter_map(|(i, &x)| (i != u).then_some(x))
                            .collect();
                        let raw: Vec<i64> = nshp.iter().map(|x| x.val).collect();
                        return Val::Tensor(SymTensor {
                            name: t.name,
                            tensor_id: t.tensor_id,
                            shape: nshp,
                            contig_strides: make_contig_strides(&raw),
                            strides: nst,
                            buf_numel: t.buf_numel,
                            is_input: t.is_input,
                            is_compact_alloc: t.is_compact_alloc,
                            is_contiguous_normalized: t.is_contiguous_normalized,
                            rank: t.rank.after_dim_change(),
                            value_bound: t.value_bound,
                        });
                    }
                }
                Val::Tensor(t)
            }
            "unsqueeze" => {
                if let Some(d) = pos_vals.first().and_then(val_as_i64) {
                    let rk = t.shape.len() as i64;
                    let idx = if d < 0 { rk + 1 + d } else { d };
                    if idx >= 0 && idx <= rk {
                        let u = idx as usize;
                        let mut nshp = t.shape.clone();
                        let mut nst = t.strides.clone();
                        let pitch = if u < nst.len() {
                            nst[u]
                        } else {
                            DualInt::constant(1)
                        };
                        nshp.insert(u, DualInt::constant(1));
                        nst.insert(u, pitch);
                        let raw: Vec<i64> = nshp.iter().map(|x| x.val).collect();
                        return Val::Tensor(SymTensor {
                            name: t.name,
                            tensor_id: t.tensor_id,
                            shape: nshp,
                            contig_strides: make_contig_strides(&raw),
                            strides: nst,
                            buf_numel: t.buf_numel,
                            is_input: t.is_input,
                            is_compact_alloc: t.is_compact_alloc,
                            is_contiguous_normalized: t.is_contiguous_normalized,
                            rank: t.rank.after_dim_change(),
                            value_bound: t.value_bound,
                        });
                    }
                }
                Val::Tensor(t)
            }
            "index_select" if pos_vals.len() >= 2 => {
                let mut nshp = t.shape.clone();
                if let Val::Tensor(idx_t) = &pos_vals[1] {
                    if !idx_t.shape.is_empty() && !nshp.is_empty() {
                        nshp[0] = idx_t.shape[0];
                    }
                }
                let raw: Vec<i64> = nshp.iter().map(|x| x.val).collect();
                let cst = make_contig_strides(&raw);
                Val::Tensor(SymTensor {
                    name: format!("{}_sel", t.name),
                    tensor_id: t.tensor_id,
                    shape: nshp,
                    strides: cst.iter().copied().map(DualInt::constant).collect(),
                    contig_strides: cst,
                    buf_numel: prod_i64(&raw),
                    is_input: false,
                    is_compact_alloc: true,
                    is_contiguous_normalized: true,
                    rank: t.rank,
                    value_bound: None,
                })
            }
            "reshape" | "view" => {
                // `tensor.view(torch.uint8)` / `tensor.view(dtype)` is a bit-cast preserving rank & strides!
                if attr == "view" && pos_vals.len() == 1 && matches!(pos_vals[0], Val::Unknown) {
                    return Val::Tensor(SymTensor {
                        rank: RankFact::Guess,
                        ..t
                    });
                }
                if attr == "view" && !t.is_contiguous_normalized && t.shape.len() >= 2 {
                    let sev = if self.strict_schema || self.policy.strict_portability {
                        Severity::Error
                    } else {
                        Severity::Warning
                    };
                    self.emit(
                        "KP41",
                        sev,
                        line,
                        format!("view_noncontig:{}", t.name),
                        format!(
                            "host-view-on-noncontiguous: `{}.view(...)` fails at runtime when `{}` has non-contiguous outer strides; use `.reshape(...)` or `.contiguous().view(...)`",
                            t.name, t.name
                        ),
                    );
                }
                let flat_args: Vec<Val> = if pos_vals.len() == 1 {
                    if let Val::Tuple(elts) = &pos_vals[0] {
                        elts.clone()
                    } else {
                        pos_vals.to_vec()
                    }
                } else {
                    pos_vals.to_vec()
                };
                let orig_raw: Vec<i64> = t.shape.iter().map(|x| x.val).collect();
                let total = prod_i64(&orig_raw);
                let mut known_prod = 1i64;
                let mut neg1_pos: Option<usize> = None;
                let mut raw_nshp = Vec::with_capacity(flat_args.len());
                for (i, v) in flat_args.iter().enumerate() {
                    if let Some(iv) = val_as_i64(v) {
                        if iv == -1 {
                            neg1_pos = Some(i);
                            raw_nshp.push(1);
                        } else {
                            let d = iv.max(1);
                            raw_nshp.push(d);
                            known_prod = known_prod.saturating_mul(d);
                        }
                    } else {
                        raw_nshp.push(16);
                        known_prod = known_prod.saturating_mul(16);
                    }
                }
                if let Some(np) = neg1_pos {
                    raw_nshp[np] = (total / known_prod.max(1)).max(1);
                }
                let cst = make_contig_strides(&raw_nshp);
                Val::Tensor(SymTensor {
                    name: format!("{}_reshaped", t.name),
                    tensor_id: t.tensor_id,
                    shape: raw_nshp.iter().copied().map(DualInt::constant).collect(),
                    strides: cst.iter().copied().map(DualInt::constant).collect(),
                    contig_strides: cst,
                    buf_numel: prod_i64(&raw_nshp),
                    is_input: t.is_input,
                    is_compact_alloc: true,
                    is_contiguous_normalized: true,
                    rank: RankFact::known_if(rank_known),
                    value_bound: t.value_bound,
                })
            }
            _ => Val::Unknown,
        }
    }

    fn eval_torch_alloc_call(
        &mut self,
        attr: &str,
        pos_vals: &[Val],
        kw_vals: &EnvMap,
        rank_known: bool,
        line: usize,
    ) -> Val {
        if matches!(
            attr,
            "empty_like" | "zeros_like" | "ones_like" | "full_like"
        ) {
            if let Some(Val::Tensor(src)) = pos_vals.first() {
                let tid = self.next_tensor_id;
                self.next_tensor_id = self.next_tensor_id.saturating_add(1);
                let raw: Vec<i64> = src.shape.iter().map(|d| d.val).collect();
                let cst = make_contig_strides(&raw);
                return Val::Tensor(SymTensor {
                    name: format!("alloc_like_{}_L{line}", src.name),
                    tensor_id: tid,
                    shape: src.shape.clone(),
                    strides: cst.iter().copied().map(DualInt::constant).collect(),
                    contig_strides: cst,
                    buf_numel: prod_i64(&raw),
                    is_input: false,
                    is_compact_alloc: true,
                    is_contiguous_normalized: true,
                    rank: src.rank,
                    value_bound: None,
                });
            }
        }
        if matches!(attr, "empty" | "zeros" | "ones" | "full") {
            let dims_src: Vec<Val> = if let Some(sz) = kw_vals.get("size") {
                match sz {
                    Val::Tuple(elts) => elts.clone(),
                    other => vec![other.clone()],
                }
            } else {
                let slice = if attr == "full" && !pos_vals.is_empty() {
                    &pos_vals[..1]
                } else {
                    pos_vals
                };
                if slice.len() == 1 {
                    if let Val::Tuple(elts) = &slice[0] {
                        elts.clone()
                    } else {
                        slice.to_vec()
                    }
                } else {
                    slice.to_vec()
                }
            };
            let mut raw_shp = Vec::new();
            for dv in dims_src {
                match dv {
                    Val::Int(d) => raw_shp.push(d.val.max(1)),
                    Val::Tuple(elts) => {
                        for e in elts {
                            raw_shp.push(val_as_i64(&e).unwrap_or(16).max(1));
                        }
                    }
                    _ => raw_shp.push(16),
                }
            }
            if !raw_shp.is_empty() {
                let tid = self.next_tensor_id;
                self.next_tensor_id = self.next_tensor_id.saturating_add(1);
                let cst = make_contig_strides(&raw_shp);
                return Val::Tensor(SymTensor {
                    name: format!("alloc_L{line}"),
                    tensor_id: tid,
                    shape: raw_shp.iter().copied().map(DualInt::constant).collect(),
                    strides: cst.iter().copied().map(DualInt::constant).collect(),
                    contig_strides: cst,
                    buf_numel: prod_i64(&raw_shp),
                    is_input: false,
                    is_compact_alloc: true,
                    is_contiguous_normalized: true,
                    rank: RankFact::known_if(rank_known),
                    value_bound: None,
                });
            }
        }
        Val::Unknown
    }

    fn unpack_call_vals(
        &mut self,
        args: &[PyExpr],
        kwargs: &[(Option<String>, PyExpr)],
        starred_mask: u64,
        env: &mut EnvMap,
        line: usize,
    ) -> (Vec<Val>, EnvMap) {
        let mut pos = Vec::new();
        for (i, a) in args.iter().enumerate() {
            let v = self.eval_host_expr(a, env, line);
            if i < 64 && (starred_mask & (1u64 << i)) != 0 {
                if let Val::Tuple(elts) = v {
                    pos.extend(elts);
                }
            } else {
                pos.push(v);
            }
        }
        let mut kw = EnvMap::new();
        for (k_opt, vexpr) in kwargs {
            let v = self.eval_host_expr(vexpr, env, line);
            if let Some(k) = k_opt {
                kw.insert(k.clone(), v);
            } else if let Val::Dict(m) = v {
                kw.extend(m);
            }
        }
        (pos, kw)
    }

    fn eval_grid_with_meta(
        &mut self,
        grid_expr: &PyExpr,
        kfn: &PyFunc,
        pos_vals: &[Val],
        kw_vals: &EnvMap,
        env: &mut EnvMap,
        line: usize,
    ) -> Val {
        if let PyExpr::Lambda { body } = grid_expr {
            // Bind `meta` / `META` dictionary from autotune defaults + launch constexpr args!
            let mut meta_dict: EnvMap = kfn
                .autotune_defaults
                .iter()
                .map(|(k, v)| (k.clone(), Val::Int(DualInt::constant(*v))))
                .collect();
            populate_unbound_constexpr_defaults(kfn, &mut meta_dict);
            let mut tmp_kenv = EnvMap::new();
            bind_params(
                kfn,
                pos_vals,
                kw_vals,
                &self.module.global_consts,
                &mut tmp_kenv,
            );
            for (k, v) in tmp_kenv {
                if matches!(v, Val::Int(_)) {
                    meta_dict.insert(k, v);
                }
            }
            let mut sub_env = env.clone();
            sub_env.insert("meta".into(), Val::Dict(meta_dict.clone()));
            sub_env.insert("META".into(), Val::Dict(meta_dict));
            return self.eval_host_expr(body, &mut sub_env, line);
        }
        self.eval_host_expr(grid_expr, env, line)
    }

    fn eval_helper_return(&mut self, stmts: &[PyStmt], env: &mut EnvMap) -> Val {
        for st in stmts {
            match st {
                PyStmt::Return {
                    line,
                    value: Some(v),
                } => return self.eval_host_expr(v, env, *line),
                PyStmt::Assign {
                    line,
                    target,
                    value,
                } => {
                    let v = self.eval_host_expr(value, env, *line);
                    apply_assign(target, v, env);
                }
                PyStmt::If {
                    line,
                    cond,
                    then_body,
                    else_body,
                } => match self.eval_host_expr(cond, env, *line) {
                    Val::Bool(false) => return self.eval_helper_return(else_body, env),
                    _ => return self.eval_helper_return(then_body, env),
                },
                _ => {}
            }
        }
        Val::Unknown
    }

    // --- `@triton.jit` Multi-Corner Symbolic Pointer & Stride Verification ---

    fn verify_jit_launch(
        &mut self,
        kfn: &PyFunc,
        grid_val: &Val,
        pos_vals: &[Val],
        kw_vals: &EnvMap,
        _launch_line: usize,
    ) {
        let mut base_kenv: EnvMap = self
            .module
            .global_consts
            .iter()
            .map(|(k, v)| (k.clone(), Val::Int(DualInt::constant(*v))))
            .collect();
        for (k, v) in &kfn.autotune_defaults {
            base_kenv.insert(k.clone(), Val::Int(DualInt::constant(*v)));
        }
        bind_params(
            kfn,
            pos_vals,
            kw_vals,
            &self.module.global_consts,
            &mut base_kenv,
        );
        for (k, v) in kw_vals {
            if !base_kenv.contains_key(k) {
                base_kenv.insert(k.clone(), v.clone());
            }
        }
        populate_unbound_constexpr_defaults(kfn, &mut base_kenv);

        let (grid_dims, has_exact_grid) = extract_grid_dims(grid_val);
        for corner in CORNERS {
            self.indptr_reads = 0;
            let pids = [
                DualInt::constant(if corner.pid_high {
                    (grid_dims[0] - 1).max(0)
                } else {
                    0
                }),
                DualInt::constant(if corner.pid_high {
                    (grid_dims[1] - 1).max(0)
                } else {
                    0
                }),
                DualInt::constant(if corner.pid_high {
                    (grid_dims[2] - 1).max(0)
                } else {
                    0
                }),
            ];
            let mut kenv = base_kenv.clone();
            let _ =
                self.exec_kernel_stmts(&kfn.body, &mut kenv, &pids, corner, true, has_exact_grid);
        }
    }

    fn exec_kernel_stmts(
        &mut self,
        stmts: &[PyStmt],
        kenv: &mut EnvMap,
        pids: &[DualInt; 3],
        corner: CornerMode,
        mut active_guard: bool,
        check_oob: bool,
    ) -> bool {
        for st in stmts {
            if !active_guard {
                break;
            }
            match st {
                PyStmt::Return { .. } => return false,
                PyStmt::Assign {
                    line,
                    target,
                    value,
                } => {
                    let v = self.eval_kernel_expr(
                        value,
                        kenv,
                        pids,
                        corner,
                        active_guard,
                        *line,
                        check_oob,
                    );
                    apply_assign(target, v, kenv);
                }
                PyStmt::AugAssign {
                    line,
                    target,
                    op,
                    value,
                } => {
                    let cur = kenv.get(target).cloned().unwrap_or(Val::Unknown);
                    let rhs = self.eval_kernel_expr(
                        value,
                        kenv,
                        pids,
                        corner,
                        active_guard,
                        *line,
                        check_oob,
                    );
                    kenv.insert(target.clone(), combine_ptr_or_arith(*op, &cur, &rhs));
                }
                PyStmt::For {
                    line,
                    var,
                    iter,
                    body,
                } => {
                    if let Some((iv_val, precise, nonempty)) =
                        self.make_loop_ivar(iter, kenv, pids, corner, *line)
                    {
                        if nonempty {
                            let prev = kenv.insert(var.clone(), Val::Int(iv_val));
                            let _ = self.exec_kernel_stmts(
                                body,
                                kenv,
                                pids,
                                corner,
                                active_guard,
                                check_oob && precise,
                            );
                            if let Some(old_v) = prev {
                                kenv.insert(var.clone(), old_v);
                            }
                        }
                    }
                }
                PyStmt::If {
                    line,
                    cond,
                    then_body,
                    else_body,
                } => match self.eval_kernel_expr(
                    cond,
                    kenv,
                    pids,
                    corner,
                    active_guard,
                    *line,
                    check_oob,
                ) {
                    Val::Bool(c) => {
                        let branch = if c { then_body } else { else_body };
                        if !branch.is_empty() {
                            let cont = self.exec_kernel_stmts(
                                branch,
                                kenv,
                                pids,
                                corner,
                                active_guard,
                                check_oob,
                            );
                            if !cont {
                                active_guard = false;
                            }
                        }
                    }
                    _ => {
                        if !then_body.is_empty() {
                            let mut sub_t = kenv.clone();
                            let _ = self.exec_kernel_stmts(
                                then_body,
                                &mut sub_t,
                                pids,
                                corner,
                                active_guard,
                                false,
                            );
                        }
                        if !else_body.is_empty() {
                            let mut sub_f = kenv.clone();
                            let _ = self.exec_kernel_stmts(
                                else_body,
                                &mut sub_f,
                                pids,
                                corner,
                                active_guard,
                                false,
                            );
                        }
                    }
                },
                // The number of passes is unknown, so an access in the body proves no overrun.
                PyStmt::While { line, cond, body } => {
                    let c = self.eval_kernel_expr(
                        cond,
                        kenv,
                        pids,
                        corner,
                        active_guard,
                        *line,
                        check_oob,
                    );
                    if !matches!(c, Val::Bool(false)) {
                        let mut sub = kenv.clone();
                        self.exec_kernel_stmts(body, &mut sub, pids, corner, active_guard, false);
                    }
                }
                PyStmt::Expr { line, expr } => {
                    let _ = self.eval_kernel_expr(
                        expr,
                        kenv,
                        pids,
                        corner,
                        active_guard,
                        *line,
                        check_oob,
                    );
                }
                _ => {}
            }
        }
        active_guard
    }

    fn make_loop_ivar(
        &mut self,
        iter: &PyExpr,
        kenv: &mut EnvMap,
        pids: &[DualInt; 3],
        corner: CornerMode,
        line: usize,
    ) -> Option<(DualInt, bool, bool)> {
        let PyExpr::Call { func, args, .. } = iter else {
            return Some((DualInt::constant(0), false, true));
        };
        let is_range = match func.as_ref() {
            PyExpr::Name(nm) => nm == "range",
            PyExpr::Attr { attr, .. } => matches!(attr.as_str(), "range" | "static_range"),
            _ => false,
        };
        if !is_range {
            return Some((DualInt::constant(0), false, true));
        }
        let evaled: Vec<Val> = args
            .iter()
            .map(|a| self.eval_kernel_expr(a, kenv, pids, corner, true, line, false))
            .collect();
        let (start, stop, step) = match evaled.as_slice() {
            [Val::Int(st)] => (0i64, st.val, 1i64),
            [Val::Int(lo), Val::Int(hi)] => (lo.val, hi.val, 1i64),
            [Val::Int(lo), Val::Int(hi), Val::Int(sp)] if sp.val > 0 => (lo.val, hi.val, sp.val),
            _ => return Some((DualInt::constant(0), false, true)),
        };
        if stop <= start {
            return Some((DualInt::constant(start), true, false));
        }
        let iv = if corner.loop_high {
            let steps = (stop - 1 - start) / step;
            start + steps * step
        } else {
            start
        };
        Some((DualInt::constant(iv), true, true))
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_kernel_expr(
        &mut self,
        expr: &PyExpr,
        kenv: &mut EnvMap,
        pids: &[DualInt; 3],
        corner: CornerMode,
        active_guard: bool,
        line: usize,
        check_oob: bool,
    ) -> Val {
        match expr {
            PyExpr::Int(v) => Val::Int(DualInt::constant(*v)),
            PyExpr::Float(f) => Val::Float(*f),
            PyExpr::Bool(b) => Val::Bool(*b),
            PyExpr::Name(nm) => kenv.get(nm).cloned().unwrap_or(Val::Unknown),
            PyExpr::Subscript { base, .. } => {
                // `offs[:, None]` / `ptr[None, :]` broadcast slicing inside Triton JIT preserves underlying vector range!
                self.eval_kernel_expr(base, kenv, pids, corner, active_guard, line, check_oob)
            }
            PyExpr::Unary { op, expr: sub } => {
                let sv =
                    self.eval_kernel_expr(sub, kenv, pids, corner, active_guard, line, check_oob);
                match (op, sv) {
                    (UnaryOp::Neg, Val::Int(d)) => Val::Int(d.neg()),
                    (UnaryOp::Invert | UnaryOp::Not, Val::Bool(b)) => Val::Bool(!b),
                    _ => Val::Unknown,
                }
            }
            PyExpr::BinOp { op, left, right } => {
                let lv =
                    self.eval_kernel_expr(left, kenv, pids, corner, active_guard, line, check_oob);
                let rv =
                    self.eval_kernel_expr(right, kenv, pids, corner, active_guard, line, check_oob);
                combine_ptr_or_arith(*op, &lv, &rv)
            }
            PyExpr::Call {
                func, args, kwargs, ..
            } => {
                if let PyExpr::Attr { base, attr } = func.as_ref() {
                    if attr == "to" {
                        return self.eval_kernel_expr(
                            base,
                            kenv,
                            pids,
                            corner,
                            active_guard,
                            line,
                            check_oob,
                        );
                    }
                    if let PyExpr::Name(mod_nm) = base.as_ref() {
                        if mod_nm == "tl" || mod_nm == "ext" {
                            return self.eval_tl_call(
                                attr,
                                args,
                                kwargs,
                                kenv,
                                pids,
                                corner,
                                active_guard,
                                line,
                                check_oob,
                            );
                        }
                    }
                    self.eval_kernel_expr(base, kenv, pids, corner, active_guard, line, check_oob);
                }
                for a in args.iter().chain(kwargs.iter().map(|(_, v)| v)) {
                    self.eval_kernel_expr(a, kenv, pids, corner, active_guard, line, check_oob);
                }
                Val::Unknown
            }
            PyExpr::IfExp {
                cond,
                then_expr,
                else_expr,
            } => {
                let c =
                    self.eval_kernel_expr(cond, kenv, pids, corner, active_guard, line, check_oob);
                if let Val::Bool(c) = c {
                    let taken = if c { then_expr } else { else_expr };
                    return self.eval_kernel_expr(
                        taken,
                        kenv,
                        pids,
                        corner,
                        active_guard,
                        line,
                        check_oob,
                    );
                }
                for e in [then_expr, else_expr] {
                    self.eval_kernel_expr(e, kenv, pids, corner, active_guard, line, false);
                }
                Val::Unknown
            }
            PyExpr::Tuple(items) => {
                for e in items {
                    self.eval_kernel_expr(e, kenv, pids, corner, active_guard, line, check_oob);
                }
                Val::Unknown
            }
            PyExpr::Attr { base, .. } => {
                self.eval_kernel_expr(base, kenv, pids, corner, active_guard, line, check_oob);
                Val::Unknown
            }
            _ => Val::Unknown,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_tl_call(
        &mut self,
        attr: &str,
        args: &[PyExpr],
        kwargs: &[(Option<String>, PyExpr)],
        kenv: &mut EnvMap,
        pids: &[DualInt; 3],
        corner: CornerMode,
        active_guard: bool,
        line: usize,
        check_oob: bool,
    ) -> Val {
        match attr {
            "program_id" => {
                let ax_expr = args.first().or_else(|| {
                    kwargs
                        .iter()
                        .find_map(|(k, v)| (k.as_deref() == Some("axis")).then_some(v))
                });
                if let Some(ae) = ax_expr {
                    if let Some(ax) = val_as_i64(&self.eval_kernel_expr(
                        ae,
                        kenv,
                        pids,
                        corner,
                        active_guard,
                        line,
                        false,
                    )) {
                        if (0..3).contains(&ax) {
                            return Val::Int(pids[ax as usize]);
                        }
                    }
                }
            }
            "arange" if args.len() == 2 => {
                let lo = self.eval_kernel_expr(
                    &args[0],
                    kenv,
                    pids,
                    corner,
                    active_guard,
                    line,
                    check_oob,
                );
                let hi = self.eval_kernel_expr(
                    &args[1],
                    kenv,
                    pids,
                    corner,
                    active_guard,
                    line,
                    check_oob,
                );
                if let (Val::Int(l), Val::Int(h)) = (lo, hi) {
                    let v = if corner.lane_high {
                        (h.val - 1).max(l.val)
                    } else {
                        l.val
                    };
                    return Val::Int(DualInt::constant(v));
                }
            }
            "cdiv" if args.len() == 2 => {
                let a = self.eval_kernel_expr(
                    &args[0],
                    kenv,
                    pids,
                    corner,
                    active_guard,
                    line,
                    check_oob,
                );
                let b = self.eval_kernel_expr(
                    &args[1],
                    kenv,
                    pids,
                    corner,
                    active_guard,
                    line,
                    check_oob,
                );
                if let (Val::Int(av), Val::Int(bv)) = (a, b) {
                    return Val::Int(av.add(&bv.sub(&DualInt::constant(1))).floor_div(&bv));
                }
            }
            "where" if args.len() == 3 => {
                let c = self.eval_kernel_expr(
                    &args[0],
                    kenv,
                    pids,
                    corner,
                    active_guard,
                    line,
                    check_oob,
                );
                let tv = self.eval_kernel_expr(
                    &args[1],
                    kenv,
                    pids,
                    corner,
                    active_guard,
                    line,
                    check_oob,
                );
                let fv = self.eval_kernel_expr(
                    &args[2],
                    kenv,
                    pids,
                    corner,
                    active_guard,
                    line,
                    check_oob,
                );
                if let Val::Bool(b) = c {
                    return if b { tv } else { fv };
                }
            }
            "maximum" | "minimum" if args.len() == 2 => {
                let a = self.eval_kernel_expr(
                    &args[0],
                    kenv,
                    pids,
                    corner,
                    active_guard,
                    line,
                    check_oob,
                );
                let b = self.eval_kernel_expr(
                    &args[1],
                    kenv,
                    pids,
                    corner,
                    active_guard,
                    line,
                    check_oob,
                );
                if let (Val::Int(av), Val::Int(bv)) = (a, b) {
                    let pick_a = if attr == "maximum" {
                        av.val >= bv.val
                    } else {
                        av.val <= bv.val
                    };
                    return Val::Int(if pick_a { av } else { bv });
                }
            }
            "load" | "store" if !args.is_empty() => {
                let ptr_val = self.eval_kernel_expr(
                    &args[0],
                    kenv,
                    pids,
                    corner,
                    active_guard,
                    line,
                    check_oob,
                );
                let mask_at = if attr == "load" { 1 } else { 2 };
                let mut mask = args.get(mask_at);
                let mut rest: Vec<&PyExpr> = Vec::new();
                for (i, a) in args.iter().enumerate().skip(1) {
                    if i != mask_at {
                        rest.push(a);
                    }
                }
                for (k, v) in kwargs {
                    if k.as_deref() == Some("mask") {
                        mask = Some(v);
                    } else {
                        rest.push(v);
                    }
                }
                for e in rest {
                    self.eval_kernel_expr(e, kenv, pids, corner, active_guard, line, check_oob);
                }
                let has_mask = mask.is_some();
                let mask_bool = match mask {
                    None => Some(true),
                    Some(m) => match self.eval_kernel_expr(
                        m,
                        kenv,
                        pids,
                        corner,
                        active_guard,
                        line,
                        check_oob,
                    ) {
                        Val::Bool(b) => Some(b),
                        _ => None,
                    },
                };
                return self.check_memory_op(
                    attr,
                    ptr_val,
                    mask_bool,
                    has_mask,
                    corner,
                    active_guard,
                    line,
                    check_oob,
                );
            }
            _ => {
                for a in args.iter().chain(kwargs.iter().map(|(_, v)| v)) {
                    self.eval_kernel_expr(a, kenv, pids, corner, active_guard, line, check_oob);
                }
            }
        }
        Val::Unknown
    }

    #[allow(clippy::too_many_arguments)]
    fn check_memory_op(
        &mut self,
        op_kind: &str,
        ptr_val: Val,
        mask_bool: Option<bool>,
        has_mask: bool,
        corner: CornerMode,
        active_guard: bool,
        line: usize,
        check_oob: bool,
    ) -> Val {
        let (tensor, offset) = match ptr_val {
            Val::Tensor(t) => (t, DualInt::constant(0)),
            Val::Ptr(t, off) => (t, off),
            _ => return Val::Unknown,
        };

        // 1. Buffer Out-of-Bounds Check (`KP42`)
        if check_oob && (!has_mask || mask_bool.is_some()) {
            let eff_guard = active_guard && mask_bool.unwrap_or(true);
            if eff_guard && (offset.val < 0 || offset.val >= tensor.buf_numel) {
                let has_foreign_stride = offset.has_grads() && tensor.is_compact_alloc;
                let sev = if self.strict_schema || has_foreign_stride {
                    Severity::Error
                } else {
                    Severity::Warning
                };
                self.emit(
                    "KP42",
                    sev,
                    line,
                    format!("oob:{}:{op_kind}", tensor.name),
                    format!(
                        "kernel-buffer-oob: `tl.{op_kind}` on `{}` can access offset={} outside physical buffer [0, {})",
                        tensor.name, offset.val, tensor.buf_numel
                    ),
                );
            }
        }

        // 2. Universal Outer Stride-Invariance & Cross-Tensor Stride Mixup Check (`KP43`)
        let stride_guard = active_guard && mask_bool.unwrap_or(true);
        let check_axes = if !self.strict_schema {
            tensor.shape.len()
        } else {
            tensor.shape.len().saturating_sub(1)
        };
        if tensor.is_input && !tensor.is_contiguous_normalized && check_axes >= 1 {
            for m in 0..check_axes {
                // Read actual symbolic stride variable ID from `tensor.strides[m]` (survives `.squeeze(d)` / `.T`!).
                let Some((own_sid, _)) = tensor.strides[m].first_grad() else {
                    continue;
                };
                let depends_here = offset.grad_of(own_sid) != 0;
                let foreign_here = offset.any_foreign_tensor_grad(tensor.tensor_id).is_some();
                let obs = self
                    .stride_obs
                    .entry((line, tensor.tensor_id, m))
                    .or_insert_with(|| StrideAxisObs {
                        tensor_name: tensor.name.clone(),
                        op_kind: op_kind.to_string(),
                        ..Default::default()
                    });
                if depends_here {
                    obs.depends_own = true;
                }
                if foreign_here {
                    obs.has_foreign = true;
                }
                let dim_m = tensor.shape[m].val;
                let cs_m = tensor.contig_strides[m].max(1);
                if stride_guard && dim_m >= 2 && offset.contig >= 0 {
                    let idx_m = if m == 0 {
                        offset.contig / cs_m
                    } else {
                        let cs_prev = tensor.contig_strides[m - 1].max(1);
                        (offset.contig % cs_prev) / cs_m
                    };
                    if idx_m >= 1 {
                        obs.reached_outer = true;
                        obs.sample_idx = idx_m;
                    }
                }
            }
        }

        if let Some((bk, ub)) = tensor.value_bound {
            let loaded = match bk {
                SymbolicBoundKind::IdxOrNeg1Lt => {
                    if corner.idx_high {
                        (ub - 1).max(0)
                    } else {
                        -1
                    }
                }
                SymbolicBoundKind::NonNegLt => {
                    if corner.idx_high {
                        (ub - 1).max(0)
                    } else {
                        0
                    }
                }
                SymbolicBoundKind::PosLe => {
                    if corner.idx_high {
                        ub.max(1)
                    } else {
                        1
                    }
                }
                SymbolicBoundKind::IndptrLe => {
                    // Successive indptr loads (`beg = load(indptr + b)`, `end = load(indptr + b + 1)`)
                    // return `0` then `ub` so `end - beg = ub > 0` exercises loop bodies!
                    let step = self.indptr_reads;
                    self.indptr_reads = self.indptr_reads.wrapping_add(1);
                    if step.is_multiple_of(2) {
                        0
                    } else {
                        ub.max(1)
                    }
                }
            };
            return Val::Int(DualInt::constant(loaded));
        }
        Val::Unknown
    }
}

fn check_all_masked_softmax_nan(
    module: &PyModule,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    for kfn in module.jit_funcs.values() {
        let end_line = kfn
            .body
            .iter()
            .map(stmt_max_line)
            .max()
            .unwrap_or(kfn.line)
            .min(raw_lines.len());
        let start_idx = kfn.line.saturating_sub(1).min(end_line);
        let body_slice = &raw_lines[start_idx..end_line];
        let joined = body_slice.join("\n");
        let low = joined.to_ascii_lowercase();
        let has_neginf_mask = low.contains("-float('inf')")
            || low.contains("-float(\"inf\")")
            || low.contains("float('-inf')")
            || low.contains("float(\"-inf\")");
        if !has_neginf_mask {
            continue;
        }

        // Check A: Softcapping `tanh(... / softcap)` applied after `-inf` masked load without
        // re-masking `tl.where(..., -inf)` before `tl.max(` (`tanh(-inf) == -1.0` finite leak).
        if low.contains("tanh(") && joined.contains("tl.max(") {
            let mut saw_neginf = false;
            let mut saw_tanh_line: Option<(usize, &str)> = None;
            let mut remasked_after_tanh = false;
            for (rel, rl) in body_slice.iter().enumerate() {
                let no_cmt = rl.split('#').next().unwrap_or(rl);
                let l = no_cmt.to_ascii_lowercase();
                if l.contains("float('-inf')")
                    || l.contains("float(\"-inf\")")
                    || l.contains("-float('inf')")
                    || l.contains("-float(\"inf\")")
                {
                    if saw_tanh_line.is_some() && l.contains("tl.where") {
                        remasked_after_tanh = true;
                    } else {
                        saw_neginf = true;
                    }
                }
                if saw_neginf && l.contains("tanh(") && saw_tanh_line.is_none() {
                    saw_tanh_line = Some((start_idx + rel + 1, rl));
                }
                if let Some((tline, trl)) = saw_tanh_line {
                    if no_cmt.contains("tl.max(") {
                        if !remasked_after_tanh
                            && dedup.insert(("KP47".into(), tline, format!("softcap:{}", kfn.name)))
                        {
                            diags.push(LintDiagnostic {
                                rule_id: "KP47".into(),
                                severity: Severity::Warning,
                                line: tline,
                                message: format!(
                                    "softcap-unremasked-neginf-padding: @triton.jit '{}' applies `tanh` softcapping to `-inf`-padded logits without re-masking `-inf` before `tl.max` (`tanh(-inf) = -1` leaks finite padding into max/logsumexp)",
                                    kfn.name
                                ),
                                excerpt: excerpt_of(trl),
                            });
                        }
                        break;
                    }
                }
            }
        }

        // Check B: Online/row softmax `tl.exp(x - m)` over `-inf`-masked logits without `m == -inf` guard.
        let has_max_and_exp = joined.contains("tl.max(")
            && (joined.contains("tl.exp(") || joined.contains("tl.exp2("));
        if !has_max_and_exp {
            continue;
        }
        let has_neginf_guard = low.contains("== -float")
            || low.contains("== float('-inf')")
            || low.contains("== float(\"-inf\")")
            || low.contains("!= -float")
            || low.contains("!= float('-inf')")
            || low.contains("> -1e")
            || low.contains("maximum(") && low.contains("-1e");
        if !has_neginf_guard {
            for (rel, rl) in body_slice.iter().enumerate() {
                let no_cmt = rl.split('#').next().unwrap_or(rl);
                if (no_cmt.contains("tl.exp(") || no_cmt.contains("tl.exp2("))
                    && no_cmt.contains('-')
                {
                    let lineno = start_idx + rel + 1;
                    if dedup.insert(("KP47".into(), lineno, kfn.name.clone())) {
                        diags.push(LintDiagnostic {
                            rule_id: "KP47".into(),
                            severity: Severity::Warning,
                            line: lineno,
                            message: format!(
                                "all-masked-softmax-nan-risk: @triton.jit '{}' subtracts `tl.max` over `-inf`-masked logits without guarding `max == -inf` (`-inf - (-inf) = NaN` on empty/fully-masked rows)",
                                kfn.name
                            ),
                            excerpt: excerpt_of(rl),
                        });
                    }
                    break;
                }
            }
        }
    }
}

fn stmts_have_branch(stmts: &[PyStmt]) -> bool {
    stmts.iter().any(|s| match s {
        PyStmt::If { .. } | PyStmt::While { .. } => true,
        PyStmt::For { body, .. } => stmts_have_branch(body),
        _ => false,
    })
}

/// KP48: PR-mined high-frequency Triton defects across NVIDIA / AMD / MetaX:
/// 1) `tl.load(ptr, mask=...)` without `other=` inside arithmetic/reduction/dot kernels (uninitialized SRAM/VRAM NaN leak).
/// 2) `tl.dot` tile size `min(..., next_power_of_2(dim))` without `max(..., 16)` floor (crashes when `dim < 16`).
fn check_triton_pr_mined_hazards(
    source: &str,
    module: &PyModule,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    // 1) Masked `tl.load(..., mask=...)` missing `other=`
    for kfn in module.jit_funcs.values() {
        scan_stmts_for_masked_load_without_other(&kfn.body, &kfn.name, raw_lines, diags, dedup);
    }

    // 2) `tl.dot` sub-16 `next_power_of_2` tile crash (`min(64, triton.next_power_of_2(K))` without `max(..., 16)`)
    if source.contains("tl.dot(") && source.contains("next_power_of_2(") {
        for (idx, rl) in raw_lines.iter().enumerate() {
            let no_cmt = rl.split('#').next().unwrap_or(rl);
            if no_cmt.contains("min(")
                && no_cmt.contains("next_power_of_2(")
                && !no_cmt.contains("max(")
                && (no_cmt.contains("BK")
                    || no_cmt.contains("BV")
                    || no_cmt.contains("BM")
                    || no_cmt.contains("BN")
                    || no_cmt.contains("BLOCK_"))
            {
                let lineno = idx + 1;
                if dedup.insert(("KP48".into(), lineno, "dot_sub16".into())) {
                    diags.push(LintDiagnostic {
                        rule_id: "KP48".into(),
                        severity: Severity::Warning,
                        line: lineno,
                        message: "triton-dot-sub16-tile-crash: `min(..., next_power_of_2(dim))` without `max(..., 16)` floor produces tile < 16 when `dim < 16`, crashing `tl.dot`".into(),
                        excerpt: excerpt_of(rl),
                    });
                }
            }
        }
    }

    // 3) `triton.next_power_of_2(N)` used to size `BLOCK_SIZE` without guarding `N == 0` / `max(1, ...)`
    //    (`next_power_of_2(0) == 0` -> `tl.arange(0, 0)` compile failure on empty inputs).
    if source.contains("next_power_of_2(") && source.contains("tl.arange(") {
        let low_src = source.to_ascii_lowercase();
        let has_empty_guard = low_src.contains("== 0:")
            || low_src.contains("<= 0:")
            || low_src.contains(".numel() == 0")
            || low_src.contains("not n")
            || low_src.contains("max(1,")
            || low_src.contains("max(4,")
            || low_src.contains("max(8,")
            || low_src.contains("max(16,")
            || low_src.contains("max(32,")
            || low_src.contains("max(64,")
            || low_src.contains("max(next_power_of_2");
        if !has_empty_guard {
            for (idx, rl) in raw_lines.iter().enumerate() {
                let no_cmt = rl.split('#').next().unwrap_or(rl);
                if no_cmt.contains("next_power_of_2(") && !no_cmt.contains("max(") {
                    let lineno = idx + 1;
                    if dedup.insert(("KP48".into(), lineno, "npow2_zero".into())) {
                        diags.push(LintDiagnostic {
                            rule_id: "KP48".into(),
                            severity: Severity::Warning,
                            line: lineno,
                            message: "triton-next-pow2-zero-arange: `next_power_of_2(n)` returns `0` when `n == 0` (empty tensor), causing `tl.arange(0, 0)` compile error; guard `if n == 0: return ...` or clamp `max(16, next_power_of_2(n))`".into(),
                            excerpt: excerpt_of(rl),
                        });
                    }
                    break;
                }
            }
        }
    }
}

fn scan_stmts_for_masked_load_without_other(
    stmts: &[PyStmt],
    kname: &str,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    for st in stmts {
        match st {
            PyStmt::Assign { line, value, .. }
            | PyStmt::AugAssign { line, value, .. }
            | PyStmt::Expr { line, expr: value } => {
                check_expr_masked_load_without_other(value, *line, kname, raw_lines, diags, dedup);
            }
            PyStmt::If {
                then_body,
                else_body,
                ..
            } => {
                scan_stmts_for_masked_load_without_other(then_body, kname, raw_lines, diags, dedup);
                scan_stmts_for_masked_load_without_other(else_body, kname, raw_lines, diags, dedup);
            }
            PyStmt::For { body, .. } | PyStmt::While { body, .. } => {
                scan_stmts_for_masked_load_without_other(body, kname, raw_lines, diags, dedup);
            }
            _ => {}
        }
    }
}

fn check_expr_masked_load_without_other(
    expr: &PyExpr,
    line: usize,
    kname: &str,
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
    dedup: &mut BTreeSet<(String, usize, String)>,
) {
    match expr {
        PyExpr::Call {
            func, args, kwargs, ..
        } => {
            if let PyExpr::Attr { base, attr } = func.as_ref() {
                if attr == "load" {
                    if let PyExpr::Name(m) = base.as_ref() {
                        if m == "tl" {
                            let has_mask = kwargs.iter().any(|(k, _)| k.as_deref() == Some("mask"))
                                || args.len() >= 2;
                            let has_other =
                                kwargs.iter().any(|(k, _)| k.as_deref() == Some("other"))
                                    || args.len() >= 3;
                            if has_mask
                                && !has_other
                                && dedup.insert(("KP48".into(), line, format!("no_other:{kname}")))
                            {
                                let orig =
                                    raw_lines.get(line.saturating_sub(1)).copied().unwrap_or("");
                                diags.push(LintDiagnostic {
                                    rule_id: "KP48".into(),
                                    severity: Severity::Warning,
                                    line,
                                    message: format!(
                                        "triton-masked-load-missing-other: masked `tl.load` in '{kname}' omits `other=0.0`, leaving masked lanes uninitialized (SRAM/VRAM NaN leak into reductions/dots)"
                                    ),
                                    excerpt: excerpt_of(orig),
                                });
                            }
                        }
                    }
                }
                check_expr_masked_load_without_other(base, line, kname, raw_lines, diags, dedup);
            }
            for a in args {
                check_expr_masked_load_without_other(a, line, kname, raw_lines, diags, dedup);
            }
            for (_, v) in kwargs {
                check_expr_masked_load_without_other(v, line, kname, raw_lines, diags, dedup);
            }
        }
        PyExpr::BinOp { left, right, .. } => {
            check_expr_masked_load_without_other(left, line, kname, raw_lines, diags, dedup);
            check_expr_masked_load_without_other(right, line, kname, raw_lines, diags, dedup);
        }
        PyExpr::Unary { expr: sub, .. } | PyExpr::Attr { base: sub, .. } => {
            check_expr_masked_load_without_other(sub, line, kname, raw_lines, diags, dedup);
        }
        _ => {}
    }
}

fn widen_host_loop_accumulators(stmts: &[PyStmt], env: &mut EnvMap) {
    for st in stmts {
        match st {
            PyStmt::Assign {
                target: AssignTarget::Name(nm),
                ..
            }
            | PyStmt::AugAssign { target: nm, .. } => {
                if let Some(Val::Int(d)) = env.get(nm) {
                    if d.val == 0 {
                        env.insert(nm.clone(), Val::Int(DualInt::constant(16)));
                    }
                }
            }
            PyStmt::If {
                then_body,
                else_body,
                ..
            } => {
                widen_host_loop_accumulators(then_body, env);
                widen_host_loop_accumulators(else_body, env);
            }
            _ => {}
        }
    }
}

fn stmt_max_line(st: &PyStmt) -> usize {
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
            .map(stmt_max_line)
            .max()
            .unwrap_or(*line)
            .max(*line),
        PyStmt::For { line, body, .. } | PyStmt::While { line, body, .. } => body
            .iter()
            .map(stmt_max_line)
            .max()
            .unwrap_or(*line)
            .max(*line),
    }
}

fn populate_unbound_constexpr_defaults(kfn: &PyFunc, env: &mut EnvMap) {
    for cp in &kfn.constexpr_params {
        if env.contains_key(cp) {
            continue;
        }
        let up = cp.to_ascii_uppercase();
        if up.starts_with("BLOCK")
            || up.starts_with("TILE")
            || matches!(
                up.as_str(),
                "BM" | "BN" | "BK" | "BV" | "BT" | "BS" | "BC" | "BD"
            )
        {
            env.insert(cp.clone(), Val::Int(DualInt::constant(32)));
        } else if up.starts_with("EVEN_")
            || up.starts_with("IS_")
            || up.starts_with("USE_")
            || up.starts_with("HAS_")
        {
            env.insert(cp.clone(), Val::Bool(false));
        }
    }
}

fn bind_params(
    fn_def: &PyFunc,
    pos_vals: &[Val],
    kw_vals: &EnvMap,
    global_consts: &BTreeMap<String, i64>,
    env: &mut EnvMap,
) {
    let params: Vec<(usize, &String)> = fn_def
        .params
        .iter()
        .enumerate()
        .filter(|(_, p)| !matches!(p.as_str(), "self" | "cls" | "ctx"))
        .collect();
    for (pos_i, (orig_i, p)) in params.iter().enumerate() {
        if pos_i < pos_vals.len() {
            env.insert((*p).clone(), pos_vals[pos_i].clone());
        } else if let Some(kv) = kw_vals.get(*p) {
            env.insert((*p).clone(), kv.clone());
        } else if let Some(Some(def_expr)) = fn_def.defaults.get(*orig_i) {
            if let Some(iv) = eval_const_i64(def_expr, global_consts) {
                env.insert((*p).clone(), Val::Int(DualInt::constant(iv)));
            } else if let PyExpr::Bool(b) = def_expr {
                env.insert((*p).clone(), Val::Bool(*b));
            }
        }
    }
    if let Some(va) = &fn_def.vararg {
        let rest = if params.len() < pos_vals.len() {
            pos_vals[params.len()..].to_vec()
        } else {
            Vec::new()
        };
        env.insert(va.clone(), Val::Tuple(rest));
    }
}

/// After an `if` whose condition is unknown, note on each tensor the rank it has on the other path.
fn join_path_ranks(env: &mut EnvMap, other: &EnvMap, depth: usize) {
    for (name, val) in env.iter_mut() {
        let (Val::Tensor(a), Some(Val::Tensor(b))) = (val, other.get(name)) else {
            continue;
        };
        if a.rank == RankFact::Known && b.rank == RankFact::Known {
            if a.shape.len() != b.shape.len() {
                a.rank = RankFact::PerPath {
                    other: b.shape.len(),
                    depth,
                };
            }
        } else if a.rank != b.rank || a.shape.len() != b.shape.len() {
            a.rank = RankFact::Guess;
        }
    }
}

/// `torch.uint8`, `x.dtype`: an argument that names an element type, not a shape.
fn is_dtype_expr(expr: &PyExpr) -> bool {
    match expr {
        PyExpr::Attr { base, attr } => {
            attr == "dtype" || matches!(base.as_ref(), PyExpr::Name(n) if n == "torch")
        }
        _ => false,
    }
}

/// The parser keeps the star of `(*x.shape[:-1], n)` on the leftmost name of the element.
fn is_starred_element(expr: &PyExpr) -> bool {
    match expr {
        PyExpr::Name(nm) => nm.starts_with('*'),
        PyExpr::Attr { base, .. } | PyExpr::Subscript { base, .. } => is_starred_element(base),
        PyExpr::Call { func, .. } => is_starred_element(func),
        PyExpr::BinOp { left, .. } => is_starred_element(left),
        _ => false,
    }
}

fn apply_assign(target: &AssignTarget, val: Val, env: &mut EnvMap) {
    match target {
        AssignTarget::Name(nm) => {
            env.insert(nm.clone(), val);
        }
        AssignTarget::SelfAttr(attr) => {
            env.insert(format!("self.{attr}"), val);
        }
        AssignTarget::Tuple(names) => {
            if let Val::Tuple(mut elts) = val {
                // `a, *rest, z = t`: names before the star count from the front, names after it
                // from the back, and the starred name takes what is left.
                let starred =
                    |(i, n): (usize, &String)| Some((i, n.strip_prefix('*')?.to_string()));
                if let Some((star, name)) = names.iter().enumerate().find_map(starred) {
                    let after = names.len() - star - 1;
                    if elts.len() < star + after {
                        return;
                    }
                    let tail = elts.split_off(elts.len() - after);
                    let rest = elts.split_off(star);
                    env.insert(name, Val::Tuple(rest));
                    elts.extend(tail);
                }
                let plain = names.iter().filter(|n| !n.starts_with('*'));
                for (nm, v) in plain.zip(elts) {
                    if !nm.is_empty() && nm != "_" {
                        env.insert(nm.clone(), v);
                    }
                }
            }
        }
        AssignTarget::Other => {}
    }
}

fn apply_binop(op: BinOp, l: &Val, r: &Val) -> Val {
    match (l, r) {
        (Val::Int(a), Val::Int(b)) => match op {
            BinOp::Add => Val::Int(a.add(b)),
            BinOp::Sub => Val::Int(a.sub(b)),
            BinOp::Mul => Val::Int(a.mul(b)),
            BinOp::FloorDiv => Val::Int(a.floor_div(b)),
            BinOp::Div => Val::Float(a.val as f64 / (b.val as f64)),
            BinOp::Mod => Val::Int(a.rem(b)),
            BinOp::BitAnd => Val::Int(DualInt::constant(a.val & b.val)),
            BinOp::BitOr => Val::Int(DualInt::constant(a.val | b.val)),
            BinOp::BitXor => Val::Int(DualInt::constant(a.val ^ b.val)),
            BinOp::Shl => Val::Int(DualInt::constant(
                a.val.wrapping_shl((b.val.clamp(0, 62)) as u32),
            )),
            BinOp::Shr => Val::Int(DualInt::constant(
                a.val.wrapping_shr((b.val.clamp(0, 62)) as u32),
            )),
            BinOp::Eq => Val::Bool(a.val == b.val),
            BinOp::NotEq => Val::Bool(a.val != b.val),
            BinOp::Lt => Val::Bool(a.val < b.val),
            BinOp::LtE => Val::Bool(a.val <= b.val),
            BinOp::Gt => Val::Bool(a.val > b.val),
            BinOp::GtE => Val::Bool(a.val >= b.val),
            _ => Val::Unknown,
        },
        (Val::Bool(a), Val::Bool(b)) => match op {
            BinOp::And | BinOp::BitAnd => Val::Bool(*a && *b),
            BinOp::Or | BinOp::BitOr => Val::Bool(*a || *b),
            BinOp::Eq => Val::Bool(a == b),
            BinOp::NotEq => Val::Bool(a != b),
            _ => Val::Unknown,
        },
        (Val::Float(a), Val::Float(b)) => match op {
            BinOp::Add => Val::Float(a + b),
            BinOp::Sub => Val::Float(a - b),
            BinOp::Mul => Val::Float(a * b),
            BinOp::Div if *b != 0.0 => Val::Float(a / b),
            _ => Val::Unknown,
        },
        (Val::Int(a), Val::Float(b)) => apply_binop(op, &Val::Float(a.val as f64), &Val::Float(*b)),
        (Val::Float(a), Val::Int(b)) => apply_binop(op, &Val::Float(*a), &Val::Float(b.val as f64)),
        _ => Val::Unknown,
    }
}

fn combine_ptr_or_arith(op: BinOp, l: &Val, r: &Val) -> Val {
    if op == BinOp::Add {
        match (l, r) {
            (Val::Tensor(t), Val::Int(off)) | (Val::Int(off), Val::Tensor(t)) => {
                return Val::Ptr(t.clone(), *off);
            }
            (Val::Ptr(t, off1), Val::Int(off2)) | (Val::Int(off2), Val::Ptr(t, off1)) => {
                return Val::Ptr(t.clone(), off1.add(off2));
            }
            _ => {}
        }
    } else if op == BinOp::Sub {
        if let (Val::Ptr(t, off1), Val::Int(off2)) = (l, r) {
            return Val::Ptr(t.clone(), off1.sub(off2));
        }
    }
    apply_binop(op, l, r)
}

fn extract_grid_dims(grid_val: &Val) -> ([i64; 3], bool) {
    match grid_val {
        Val::Tuple(elts) if !elts.is_empty() => {
            let mut dims = [1i64; 3];
            for (i, e) in elts.iter().take(3).enumerate() {
                if let Val::Int(d) = e {
                    dims[i] = d.val.max(1);
                } else {
                    return ([64, 1, 1], false);
                }
            }
            (dims, true)
        }
        Val::Int(d) => ([d.val.max(1), 1, 1], true),
        _ => ([64, 1, 1], false),
    }
}

fn val_as_i64(v: &Val) -> Option<i64> {
    match v {
        Val::Int(d) => Some(d.val),
        _ => None,
    }
}

fn prod_i64(xs: &[i64]) -> i64 {
    xs.iter().fold(1i64, |acc, &x| acc.saturating_mul(x.max(1)))
}

fn make_contig_strides(shape: &[i64]) -> Vec<i64> {
    let r = shape.len();
    if r == 0 {
        return Vec::new();
    }
    let mut out = vec![1i64; r];
    for i in (0..r - 1).rev() {
        out[i] = out[i + 1].saturating_mul(shape[i + 1].max(1));
    }
    out
}
