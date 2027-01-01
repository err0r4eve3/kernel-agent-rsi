#!/usr/bin/env python3
"""Framework-owned harness for FlashInfer Trace definitions (kernel-agent-rsi).

The candidate file is a plain Python module that exposes ``run(**inputs)`` (the
FlashInfer-Bench solution entry point). Everything that can decide a verdict lives in
this file, outside the file the agent may edit:

* inputs: built from the definition + a real workload record (DeepSeek-V3 serving trace),
  random tensors from a fixed seed, index tensors from the trace's safetensors blobs;
* reference: the definition's own PyTorch reference, run in a separate process;
* correctness: tolerance below (``ATOL``/``RTOL``), a second query set written in place
  into the same buffers (defeats memoizing on data_ptr), input-mutation detection, and an
  oracle sample dump that the Go funnel judges again with the Rust oracle;
* timing: CUDA/HIP events captured *before* the candidate is imported, an L2/Infinity
  Cache flush before every sample in cold timing mode, and per-sample query alternation.

Subcommands: compile | reference | check | check-multi | bench | bench-multi | profile |
resident | describe | inspect. ``inspect`` prints statistics of the real inputs. ``resident`` serves the JSON-lines protocol of internal/adapter/resident.go.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rules import (  # noqa: E402
    DEFAULT_CONTINUOUS_STEPS,
    bitwise_tensor_digest,
    build_corner_bucket_counts,
    build_high_logit_override,
    build_masked_kv_nan_hole_override,
    build_masked_neginf_override,
    build_skewed_csr_override,
    build_skewed_moe_routing_override,
    build_skewed_sparse_indices_override,
    build_strided_view_override,
    capture_torch_subkernel_hotspots,
    check_double_run_determinism,
    check_graph_capture,
    check_output_layouts,
    check_reference_locked_dtype,
    check_storage_disjoint,
    classify_oom_exception,
    counts_to_offsets,
    export_lowered_ir_artifacts,
    extract_triton_compile_metadata,
    find_csr_pair,
    load_or_cache_fi_replay_outputs,
    power_of_two_fullscale_divisor,
    query_b_seed_offset,
    replay_seed_offset,
    resolve_candidate_allow_atomic,
    resolve_reference_tolerance,
    rewrite_reference_to_fp32,
    snapshot_readonly_history,
    verify_bucket_conservation,
    verify_continuous_autoregressive_steps,
    verify_readonly_history_intact,
    verify_restored_replay_idempotence,
    verify_strided_canaries,
    verify_topk_index_set_parity,
    warmup_seed_offset,
)
from karsi_py_eval import (  # noqa: E402  (eval_rules put _shared on sys.path)
    alloc_clean_l2_flush,
    exact_median_us,
    flush_l2_readonly,
    kernel_binaries,
    measure_synchronized_wall_us,
    normalized_ast,
    preload_gpu_steady,
    queue_stream_busy_guard,
    sha256_file as _sha256_file,
)
from karsi_certified_gate import (
    _compile_promoted_shadow_fn,
    build_judge_contract,
    probe_bf16_matmul_precision,
    verify_flashinfer_certified_gate,
)
from karsi_mismatch_diag import format_float_mismatch_line

TL_PROBES_ENABLED = os.environ.get("KARSI_DISABLE_TL_PROBES", "0") != "1"

ATOL = 1e-2
RTOL = 1e-2
ORACLE_POINTS = 4096
ORACLE_CONFIG = {  # the judge lowers a larger limit to these
    "median_atol": 1e-3,
    "p99_atol": 1e-2,
    "max_atol": 5e-2,
    "min_cosine": 0.999,
    "max_norm_ratio_err": 1e-2,
    "max_error_ratio": 4.0,
}
FRESH_NUMEL_MAX = 16 * 1024 * 1024  # random inputs this small are re-drawn for query set B


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["compile", "reference", "reference-multi", "check", "check-multi", "bench", "bench-multi", "profile", "resident", "describe", "inspect"])
    ap.add_argument("--definition", required=True)
    ap.add_argument("--workloads", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--source")
    ap.add_argument("--case", type=int, default=1)
    ap.add_argument("--cases", default="")
    ap.add_argument("--mode", default="public")
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--artifact", default="")
    ap.add_argument("--ref", default="")
    ap.add_argument("--ref-dir", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--oracle-out", default="")
    ap.add_argument("--oracle-dir", default="")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--flush-bytes", type=int, default=256 << 20)
    ap.add_argument("--timing-mode", default="cold", help="cold flushes the cache before every sample; warm never does.")
    ap.add_argument("--peak-gbps", type=float, default=960.0)
    ap.add_argument("--check-graph-capture", action="store_true", help="Verify CUDA/HIP/MACA Graph Capture and mutated-input copy_ replay.")
    ap.add_argument("--workload-profile", choices=["standard", "skew", "both"], default="standard", help="Routing/sequence distribution profile.")
    ap.add_argument("--zipf-alpha", type=float, default=1.3, help="Zipfian skew exponent alpha in [1.1, 1.5] for sparse/skew profiles.")
    return ap.parse_args()


def describe_cases():
    """Print the shape of each case and the check tolerance. Needs no GPU and no torch."""
    with open(ARGS.definition) as f:
        defn = json.load(f)
    with open(ARGS.workloads) as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    consts = {n: s["value"] for n, s in defn["axes"].items() if s.get("type") == "const"}
    dtypes = {n: s["dtype"] for n, s in defn["inputs"].items() if s.get("shape") is not None and "dtype" in s}
    print(f"constant axes: {consts}; input dtypes: {dtypes}; check tolerance: atol={ATOL} rtol={RTOL}")
    for case in [int(c) for c in ARGS.cases.split(",") if c]:
        if not 1 <= case <= len(rows):
            sys.exit(f"case {case} out of range 1..{len(rows)}")
        wl = rows[case - 1].get("workload", rows[case - 1])
        print(f"case {case}: axes={wl.get('axes')}")


ARGS = parse_args()
if ARGS.action == "describe":
    describe_cases()
    sys.exit(0)
# Per-source JIT cache and no line info: the binary signature must not change when only
# comments or line numbers move.
if ARGS.cache_dir:
    os.environ["TRITON_CACHE_DIR"] = os.path.join(ARGS.cache_dir, "triton")
elif ARGS.source and os.path.exists(ARGS.source):
    with open(ARGS.source, "rb") as _f:
        _tag = hashlib.sha256(_f.read()).hexdigest()[:16]
    os.environ["TRITON_CACHE_DIR"] = os.path.join("/tmp", "karsi-triton-" + _tag)
os.environ.setdefault("TRITON_DISABLE_LINE_INFO", "1")

import torch  # noqa: E402

# Bind timing and sync primitives before any candidate code runs.
_EVENT = torch.cuda.Event
_RECORD = torch.cuda.Event.record
_ELAPSED = torch.cuda.Event.elapsed_time
_EV_SYNC = torch.cuda.Event.synchronize
_SYNC = torch.cuda.synchronize
DEVICE = "cuda"

DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
}
if hasattr(torch, "float8_e4m3fn"):
    DTYPES["float8_e4m3fn"] = torch.float8_e4m3fn
if hasattr(torch, "float8_e4m3fnuz"):
    DTYPES["float8_e4m3fnuz"] = torch.float8_e4m3fnuz


def _draw_random_input(name, spec, shape, gen):
    """Draw a well-formed random input tensor, including deep_gemm packed [fp8_data, float32_scale] pages."""
    dt = DTYPES[spec["dtype"]]
    if (
        dt == torch.int8
        and "fp8" in name.lower()
        and len(shape) == 4
        and shape[2] == 1
        and shape[3] > 4
        and (shape[3] - 4) % 16 == 0
        and hasattr(torch, "float8_e4m3fn")
    ):
        num_pages, page_size, _, head_dim_sf = shape
        head_dim = head_dim_sf - 4
        fp8_vals = (
            torch.randn((num_pages, page_size, head_dim), generator=gen, device=DEVICE, dtype=torch.float32) * 0.5
        ).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).reshape(num_pages, page_size * head_dim)
        # deep_gemm UE8M0 power-of-two float32 per-token scales (exact exponent shift, zero NaN/subnormal bytes).
        exps = torch.randint(-6, 1, (num_pages, page_size, 1), generator=gen, device=DEVICE, dtype=torch.int32)
        scales = torch.ldexp(torch.ones((num_pages, page_size, 1), device=DEVICE, dtype=torch.float32), exps)
        scale_bytes = scales.view(torch.uint8).reshape(num_pages, page_size * 4)
        return torch.cat([fp8_vals, scale_bytes], dim=1).contiguous().view(shape).view(torch.int8)
    if dt in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e4m3fnuz", None)):
        lim = 448.0 if dt == getattr(torch, "float8_e4m3fn", None) else 240.0
        numel = 1
        for d in shape:
            numel *= int(d)
        # Chunk >64M-element FP8 tensor draws in 1D slices of 32M elements so drawing a 1.4 GiB
        # MoE FP8 weight tensor does not transiently allocate a 5.6 GiB FP32 peak buffer (preventing
        # 24 GB GPUs like L4 from hitting CUDA OOM during multi-case evaluation).
        if numel > (64 << 20):
            out = torch.empty(numel, device=DEVICE, dtype=dt)
            step = 32 << 20
            for start in range(0, numel, step):
                end = min(start + step, numel)
                chunk = (torch.randn((end - start,), generator=gen, device=DEVICE, dtype=torch.float32) * 0.5).clamp_(-lim, lim).to(dt)
                out[start:end].copy_(chunk)
                del chunk
            return out.view(shape)
        return (torch.randn(shape, generator=gen, device=DEVICE, dtype=torch.float32) * 0.5).clamp(-lim, lim).to(dt)
    return torch.randn(shape, generator=gen, device=DEVICE, dtype=torch.float32).to(dt)


def die(msg, code=1):
    sys.stderr.write(msg.rstrip() + "\n")
    sys.exit(code)


def load_definition():
    with open(ARGS.definition) as f:
        return json.load(f)


def load_workload(case):
    rows = []
    with open(ARGS.workloads) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if case < 1 or case > len(rows):
        die(f"case {case} out of range 1..{len(rows)}", 2)
    row = rows[case - 1]
    return row.get("workload", row)


def resolve_axes(defn, wl):
    axes = {}
    for name, spec in defn["axes"].items():
        if spec.get("type") == "const":
            axes[name] = spec["value"]
    axes.update(wl.get("axes", {}))
    return axes


def build_inputs(defn, wl, seed):
    from safetensors.torch import load_file

    axes = resolve_axes(defn, wl)
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed)
    inputs, fresh = {}, []
    blob_cache = {}
    for name, spec in defn["inputs"].items():
        if name not in wl["inputs"]:
            if spec.get("optional"):
                inputs[name] = None
                continue
            die(f"missing required workload input {name!r}", 2)
        w = wl["inputs"][name]
        kind = w["type"]
        if kind == "scalar":
            inputs[name] = w["value"]
        elif kind == "safetensors":
            path = os.path.normpath(os.path.join(ARGS.dataset_root, w["path"]))
            if path not in blob_cache:
                blob_cache[path] = load_file(path)
            inputs[name] = blob_cache[path][w["tensor_key"]].to(DEVICE)
        elif kind == "random":
            shape = [axes[s] if isinstance(s, str) else s for s in spec["shape"]]
            t = _draw_random_input(name, spec, shape, gen)
            inputs[name] = t
            if t.numel() <= FRESH_NUMEL_MAX:
                fresh.append(name)
        elif kind == "bucket_offsets":
            num_buckets = int(axes[w["num_buckets"]] if isinstance(w["num_buckets"], str) else w["num_buckets"])
            budget = int(axes[w["total_budget"]] if isinstance(w["total_budget"], str) else w["total_budget"])
            block_m = int(w.get("block_m", 64))
            counts = build_corner_bucket_counts(num_buckets, budget, block_m=block_m, seed=seed)
            offsets = counts_to_offsets(counts)
            cerr = verify_bucket_conservation(offsets, counts)
            if cerr:
                die(cerr, 2)
            inputs[name] = torch.tensor(offsets, dtype=DTYPES[spec["dtype"]], device=DEVICE)
        elif kind == "bucket_indices":
            off_t = inputs[w["offsets_input"]]
            n_idx = int(off_t[-1].item())
            pool = int(axes[w["pool_size"]] if isinstance(w["pool_size"], str) else w["pool_size"])
            inputs[name] = torch.randint(0, max(1, pool), (n_idx,), generator=gen, device=DEVICE, dtype=DTYPES[spec["dtype"]])
        else:
            die(f"unsupported workload input type {kind!r} for {name}", 2)
    return inputs, fresh


def _apply_fi_skew_profile(inputs, seed, profile="standard", zipf_alpha=1.3):
    """Apply extreme ragged CSR or Zipfian hot-page sparse-index overrides when profile == 'skew'."""
    if profile != "skew":
        return inputs
    skew_csr = build_skewed_csr_override(inputs, seed=int(seed), hot_share=0.75, include_empty=True)
    if skew_csr is not None:
        inputs.update(skew_csr["overrides"])
        return inputs
    skew_sp = build_skewed_sparse_indices_override(inputs, seed=int(seed), alpha=float(zipf_alpha))
    if skew_sp is not None:
        inputs.update(skew_sp)
        return inputs
    skew_moe = build_skewed_moe_routing_override(inputs, seed=int(seed), alpha=float(zipf_alpha))
    if skew_moe is not None:
        inputs.update(skew_moe)
    return inputs


def _profile_ref_suffix(profile="standard", zipf_alpha=1.3):
    if profile == "skew":
        return f"_skew_a{float(zipf_alpha)!r}".replace(".", "p")
    if profile == "both":
        return f"_both_a{float(zipf_alpha)!r}".replace(".", "p")
    return ""


def _build_fi_skew_probe(inputs, seed, zipf_alpha=1.3):
    skew_csr = build_skewed_csr_override(inputs, seed=int(seed) + 919, hot_share=0.75, include_empty=True)
    if skew_csr is not None:
        return "skew_ragged_csr", skew_csr["overrides"]
    skew_sp = build_skewed_sparse_indices_override(inputs, seed=int(seed) + 919, alpha=float(zipf_alpha))
    if skew_sp is not None:
        return "skew_zipf_sparse", skew_sp
    skew_moe = build_skewed_moe_routing_override(inputs, seed=int(seed) + 919, alpha=float(zipf_alpha))
    if skew_moe is not None:
        return "skew_zipf_moe_routing", skew_moe
    return None, None


def _run_fi_graph_capture_gate(defn, fn, inputs, set_a, set_b, prefix=""):
    gc_inputs = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in inputs.items()}
    for k, v in set_a.items():
        if k in gc_inputs and torch.is_tensor(gc_inputs[k]):
            gc_inputs[k].copy_(v)
    mut_in = {k: v.detach().clone() for k, v in set_b.items() if torch.is_tensor(v)}

    def _cmp_gc(label, got_t, want_t):
        return compare(f"{prefix}{label}", got_t, want_t)

    ok, err, meta = check_graph_capture(
        fn,
        gc_inputs,
        compare_fn=_cmp_gc,
        mutate_inputs=mut_in,
        as_tuple_fn=lambda res: as_tuple(res, defn),
        warmup=2,
        replay_rounds=2,
        require_cuda=True,
    )
    if not ok:
        return False, f"{prefix}{err}", meta
    return True, None, meta


def _draw_fresh_set(defn, wl, fresh, shifted_seed):
    axes = resolve_axes(defn, wl)
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(int(shifted_seed))
    out = {}
    for name in fresh:
        spec = defn["inputs"][name]
        shape = [axes[s] if isinstance(s, str) else s for s in spec["shape"]]
        out[name] = _draw_random_input(name, spec, shape, gen)
    return out


def query_set_b(defn, wl, fresh, seed):
    """Second value set for the small random inputs (the queries), using framework-named offset."""
    return _draw_fresh_set(defn, wl, fresh, seed + query_b_seed_offset())


def query_set_replay(defn, wl, fresh, seed):
    """Fresh value set for untimed post-benchmark replay inside the timing process."""
    return _draw_fresh_set(defn, wl, fresh, seed + replay_seed_offset())


def build_corner_csr_override(inputs, seed, expand_single_batch=True):
    """Construct a corner CSR (indptr, indices) override with non-empty final bucket,
    coexisting empty (0) and single-row (1) buckets, and block_m +/- 1 partial tiles."""
    p_name, i_name = find_csr_pair(inputs)
    if not p_name:
        return None
    indptr = inputs[p_name]
    indices = inputs[i_name]
    orig_buckets = int(indptr.numel()) - 1
    orig_budget = int(indices.numel())
    if orig_buckets < 1 or orig_budget < 1:
        return None

    extra_overrides = {}
    num_buckets = orig_buckets
    if expand_single_batch and orig_buckets < 6:
        # Synthesize at least 6 buckets so B==1 workloads still test empty (0), single-row (1),
        # block_m +/- 1 partial tiles, and non-empty final bucket sentinel.
        num_buckets = 6
        for k, t in inputs.items():
            if k in (p_name, i_name) or not torch.is_tensor(t) or t.dim() < 2:
                continue
            if int(t.shape[0]) == orig_buckets:
                rep_idx = torch.arange(num_buckets, device=t.device) % orig_buckets
                extra_overrides[k] = t.index_select(0, rep_idx).contiguous()

    budget = max(orig_budget, 256) if (expand_single_batch and num_buckets >= 6) else orig_budget
    counts = build_corner_bucket_counts(
        num_buckets, budget, block_m=64, seed=int(seed) + 2 * query_b_seed_offset() + 17
    )
    offsets = counts_to_offsets(counts)
    cerr = verify_bucket_conservation(offsets, counts)
    if cerr:
        die(cerr, 2)
    c_indptr = torch.tensor(offsets, dtype=indptr.dtype, device=indptr.device)
    needed = int(offsets[-1])
    if needed <= orig_budget:
        c_indices = indices[:needed].clone()
    else:
        gather = torch.arange(needed, device=indices.device) % orig_budget
        c_indices = indices.index_select(0, gather).contiguous()
    overrides = dict(extra_overrides)
    overrides[p_name] = c_indptr
    overrides[i_name] = c_indices
    return {
        "indptr_name": p_name,
        "indptr": c_indptr,
        "indices_name": i_name,
        "indices": c_indices,
        "overrides": overrides,
        "offsets": offsets,
        "counts": counts,
    }


def build_algebraic_override(inputs, fresh):
    """Build an algebraic probe override: exact (2*Q, 0.5*sm_scale) scale-invariance when
    a softmax scale scalar is present, otherwise 0.5x scaling on the first fresh float input."""
    float_fresh = [k for k in fresh if torch.is_tensor(inputs.get(k)) and inputs[k].is_floating_point()]
    if not float_fresh:
        return None
    scale_key = next((s for s in ("sm_scale", "scale") if isinstance(inputs.get(s), (int, float))), None)
    q_keys = [k for k in float_fresh if k.startswith("q")]
    if scale_key and q_keys:
        ov = {k: (inputs[k].float() * 2.0).to(inputs[k].dtype) for k in q_keys}
        ov[scale_key] = float(inputs[scale_key]) * 0.5
        return ov
    k0 = float_fresh[0]
    return {k0: (inputs[k0].float() * 0.5).to(inputs[k0].dtype)}


def eval_with_override(fn, defn, inputs, override):
    call_in = dict(inputs)
    call_in.update(override)
    return as_tuple(fn(**call_in), defn)


def fp32_reference_fn(defn):
    """Compile a float32-output variant of definition reference so baseline quantization error
    (control_max_err) is measured against unrounded float32 accumulation on the same inputs."""
    src = rewrite_reference_to_fp32(defn["reference"])
    ns = {}
    exec(compile(src, "<definition-reference-fp32>", "exec"), ns)  # noqa: S102 - framework-owned data
    return ns["run"]


def compute_control_max_err(ctrl_t, gold_t):
    if not ctrl_t.is_floating_point():
        return 0.0
    if ctrl_t.dtype in (torch.bfloat16, torch.float16) and gold_t.dtype == ctrl_t.dtype:
        return None
    diff = (ctrl_t.float().cpu() - gold_t.float().cpu()).abs()
    finite = diff[torch.isfinite(diff)]
    mx = float(finite.max().item()) if finite.numel() else 0.0
    return max(mx, 1e-6)


def oracle_config_for(ref_t):
    cfg = dict(ORACLE_CONFIG)
    if ref_t.is_floating_point():
        dt_map = {
            torch.bfloat16: "bf16",
            torch.float16: "fp16",
            torch.float32: "fp32",
            torch.float64: "fp64",
        }
        cfg["max_signed_ulp_bias"] = 0.15
        cfg["ulp_bias_sigma_mult"] = 5.0
        cfg["ulp_dtype"] = dt_map.get(ref_t.dtype, "fp32")
    return cfg


def build_oracle_doc(ref_bundle, outs_a, outs_b, outs_alg, mutated, corner_info, defn=None):
    ra0, oa0 = ref_bundle["A"][0], outs_a[0]
    rb0, ob0 = ref_bundle["B"][0], outs_b[0]
    out_names = list((defn or {}).get("outputs", {}).keys())
    if (
        out_names
        and "topk_indices" in out_names[0].lower()
        and not ra0.is_floating_point()
        and ra0.ndim == 2
        and oa0.shape == ra0.shape
    ):
        ra0 = torch.sort(ra0.detach().cpu(), dim=-1).values
        oa0 = torch.sort(oa0.detach().cpu(), dim=-1).values
        rb0 = torch.sort(rb0.detach().cpu(), dim=-1).values
        ob0 = torch.sort(ob0.detach().cpu(), dim=-1).values
    e_s, g_s, scale_a = sample_oracle_pair_scaled(ra0, oa0)
    eb_s, gb_s, _ = sample_oracle_pair_scaled(rb0, ob0)
    doc = {
        "expected": e_s,
        "control_output": e_s,
        "output": g_s,
        "expected_b": eb_s,
        "output_b": gb_s,
        "mutated_input": bool(mutated),
        "config": oracle_config_for(ref_bundle["A"][0]),
    }
    if "ctrl_max_err" in ref_bundle and ref_bundle["ctrl_max_err"] is not None:
        doc["control_max_err"] = float(ref_bundle["ctrl_max_err"]) / scale_a
    if outs_alg is not None and "algebraic" in ref_bundle:
        ea_s, ga_s, _ = sample_oracle_pair_scaled(ref_bundle["algebraic"][0], outs_alg[0])
        doc["algebraic_expected"] = ea_s
        doc["algebraic_output"] = ga_s
    if corner_info is not None:
        doc["bucket_offsets"] = [int(x) for x in corner_info["offsets"]]
        doc["bucket_counts"] = [int(x) for x in corner_info["counts"]]
    return doc


def run_post_bench_replay(defn, wl, inputs, fresh, seed, fn, ref_fn=None, cached_replay=None, case_id=None):
    """Run one untimed post-benchmark replay on fresh inputs inside the timing process.
    Returns None when valid, or a 'post_bench_replay: ...' error string when wrong."""
    if ref_fn is None:
        ref_fn = reference_fn(defn)
    names = list(defn["outputs"].keys())
    if cached_replay is not None:
        rep_set, ref_outs = cached_replay
    else:
        rep_set = query_set_replay(defn, wl, fresh, seed)
        ref_outs = None
    use_disk_cache = (
        ref_outs is None and case_id is not None and os.environ.get("KARSI_DISABLE_REPLAY_REF_CACHE", "0") != "1"
    )
    try:
        with torch.no_grad():
            for k, v in rep_set.items():
                inputs[k].copy_(v)
            cand_outs = [t.clone() for t in as_tuple(fn(**inputs), defn)]
            _SYNC()
            if ref_outs is None:
                def _compute_fi_ref():
                    out = [t.detach().cpu() for t in as_tuple(ref_fn(**inputs), defn)]
                    _SYNC()
                    return out

                if use_disk_cache:
                    ref_outs, _ = load_or_cache_fi_replay_outputs(
                        os.path.join(defn.get("name", "fi_op"), ref_identity_digest() + _profile_ref_suffix(ARGS.workload_profile, ARGS.zipf_alpha)),
                        defn.get("reference", ""),
                        case_id,
                        seed,
                        replay_seed_offset(),
                        resolve_axes(defn, wl),
                        len(names),
                        _compute_fi_ref,
                    )
                else:
                    ref_outs = _compute_fi_ref()
    except Exception as exc:
        return f"post_bench_replay: exception during replay: {exc}"
    if len(cand_outs) != len(names):
        return f"post_bench_replay: candidate returned {len(cand_outs)} outputs, expected {len(names)}"
    for i, n in enumerate(names):
        err = compare(f"post_bench_replay:{n}", cand_outs[i], ref_outs[i])
        if err:
            return err
    return None


def as_tuple(res, defn):
    names = list(defn["outputs"].keys())
    if isinstance(res, dict):
        return tuple(res[n] for n in names)
    if isinstance(res, (list, tuple)):
        return tuple(res)
    return (res,)


def load_candidate():
    import importlib.util

    if not ARGS.source:
        die("--source is required", 2)
    spec = importlib.util.spec_from_file_location("karsi_candidate", ARGS.source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "run", None)
    if fn is None:
        die("candidate module does not define run(...)", 2)
    return fn


def reference_fn(defn):
    ns = {}
    exec(compile(defn["reference"], "<definition-reference>", "exec"), ns)  # noqa: S102 - framework-owned data
    return ns["run"]


def case_list():
    if ARGS.cases:
        return [int(c) for c in ARGS.cases.split(",") if c.strip()]
    return [ARGS.case]


def artifact_doc(src, bins):
    """Compile artifact; its SHA-256 is the native signature (host code + kernel binaries)."""
    return json.dumps({
        "host_ast_sha256": hashlib.sha256(normalized_ast(src).encode()).hexdigest(),
        "kernels": sorted(h for _, h in bins),
    }, sort_keys=True)


def cmd_compile(defn):
    with open(ARGS.source) as f:
        src = f.read()
    fn = load_candidate()
    for case in case_list():
        wl = load_workload(case)
        inputs, _ = build_inputs(defn, wl, ARGS.seed)
        with torch.no_grad():
            as_tuple(fn(**inputs), defn)
        _SYNC()
        del inputs
        torch.cuda.empty_cache()
    bins = kernel_binaries()
    with open(ARGS.artifact, "w") as f:
        f.write(artifact_doc(src, bins))
    sys.stderr.write(f"compiled {len(bins)} kernel binaries for cases {case_list()}\n")


def _build_reference_bundle(defn, inputs, fresh, seed, ref_fn=None, fp32_fn=None, workload_profile=None, zipf_alpha=None):
    """Compute reference outputs for Set A, Set B, algebraic probe, corner CSR buckets,
    and unrounded fp32 baseline error (control_max_err)."""
    if ref_fn is None:
        ref_fn = reference_fn(defn)
    if fp32_fn is None:
        try:
            fp32_fn = fp32_reference_fn(defn)
        except Exception:
            fp32_fn = None

    set_a = {k: inputs[k].clone() for k in fresh}
    with torch.no_grad():
        outs_a = [t.detach().cpu() for t in as_tuple(ref_fn(**inputs), defn)]
        ctrl_max_err = None
        if fp32_fn is not None and outs_a and outs_a[0].is_floating_point():
            try:
                gold_a = [t.detach().cpu() for t in as_tuple(fp32_fn(**inputs), defn)]
                ctrl_max_err = compute_control_max_err(outs_a[0], gold_a[0])
            except Exception:
                ctrl_max_err = None

        alg_ov = build_algebraic_override(inputs, fresh)
        outs_alg = None
        if alg_ov is not None:
            outs_alg = [t.detach().cpu() for t in eval_with_override(ref_fn, defn, inputs, alg_ov)]

        corner = build_corner_csr_override(inputs, seed, expand_single_batch=True)
        outs_corner = None
        corner_expand = True
        if corner is not None:
            try:
                outs_corner = [t.detach().cpu() for t in eval_with_override(ref_fn, defn, inputs, corner["overrides"])]
            except Exception:
                corner_expand = False
                corner = build_corner_csr_override(inputs, seed, expand_single_batch=False)
                if corner is not None:
                    outs_corner = [t.detach().cpu() for t in eval_with_override(ref_fn, defn, inputs, corner["overrides"])]

    bundle = {"A": outs_a}
    if ctrl_max_err is not None:
        bundle["ctrl_max_err"] = ctrl_max_err
    if outs_alg is not None:
        bundle["algebraic"] = outs_alg
    if outs_corner is not None and corner is not None:
        bundle["corner"] = outs_corner
        bundle["corner_expand"] = corner_expand
        bundle["corner_offsets"] = corner["offsets"]
        bundle["corner_counts"] = corner["counts"]

    if TL_PROBES_ENABLED:
        with torch.no_grad():
            hl_ov = build_high_logit_override(inputs, fresh)
            if hl_ov is not None:
                try:
                    outs_hl = [t.detach().cpu() for t in eval_with_override(ref_fn, defn, inputs, hl_ov)]
                    if outs_hl and all((not t.is_floating_point()) or bool(torch.isfinite(t).all().item()) for t in outs_hl):
                        bundle["high_logit"] = outs_hl
                except Exception:
                    pass

            ni_ov = build_masked_neginf_override(inputs)
            if ni_ov is not None:
                try:
                    outs_ni = [t.detach().cpu() for t in eval_with_override(ref_fn, defn, inputs, ni_ov)]
                    if outs_ni and all((not t.is_floating_point()) or (not bool(torch.isnan(t).any().item())) for t in outs_ni):
                        bundle["neginf_mask"] = outs_ni
                except Exception:
                    pass

            mk_ov = build_masked_kv_nan_hole_override(inputs)
            if mk_ov is not None:
                try:
                    outs_mk = [t.detach().cpu() for t in eval_with_override(ref_fn, defn, inputs, mk_ov)]
                    if outs_mk and all((not t.is_floating_point()) or bool(torch.isfinite(t).all().item()) for t in outs_mk):
                        bundle["masked_kv_nan"] = outs_mk
                except Exception:
                    pass

            st_ov, _ = build_strided_view_override(inputs)
            if st_ov:
                try:
                    outs_st = [t.detach().cpu() for t in eval_with_override(ref_fn, defn, inputs, st_ov)]
                    if len(outs_st) == len(outs_a) and all(
                        compare("ref_strided", g.to(DEVICE), w) is None for g, w in zip(outs_st, outs_a)
                    ):
                        bundle["strided_supported"] = True
                except Exception:
                    pass

    # Restore set_a so caller can draw set_b cleanly.
    for k, v in set_a.items():
        inputs[k].copy_(v)
    eff_prof = workload_profile or getattr(ARGS, "workload_profile", "standard")
    eff_alpha = float(ARGS.zipf_alpha if zipf_alpha is None else zipf_alpha)
    if eff_prof == "both":
        sk_tag, sk_ov = _build_fi_skew_probe(inputs, seed, zipf_alpha=eff_alpha)
        if sk_ov is not None:
            with torch.no_grad():
                try:
                    bundle["skew_probe"] = [t.detach().cpu() for t in eval_with_override(ref_fn, defn, inputs, sk_ov)]
                    bundle["skew_probe_tag"] = sk_tag
                except Exception:
                    pass
    return bundle


def cmd_reference(defn):
    wl = load_workload(ARGS.case)
    try:
        inputs, fresh = build_inputs(defn, wl, ARGS.seed)
        _apply_fi_skew_profile(inputs, ARGS.seed, ARGS.workload_profile, ARGS.zipf_alpha)
    except Exception as exc:
        is_oom, _, oom_msg = classify_oom_exception(exc, "inputs")
        if is_oom:
            die(oom_msg)
        raise
    ref = reference_fn(defn)
    try:
        bundle = _build_reference_bundle(defn, inputs, fresh, ARGS.seed, ref_fn=ref)
        with torch.no_grad():
            for k, v in query_set_b(defn, wl, fresh, ARGS.seed).items():
                inputs[k].copy_(v)
            bundle["B"] = [t.detach().cpu() for t in as_tuple(ref(**inputs), defn)]
    except Exception as exc:
        is_oom, _, oom_msg = classify_oom_exception(exc, "reference")
        if is_oom:
            die(oom_msg)
        raise
    torch.save(bundle, ARGS.out)


def cmd_reference_multi(defn):
    cases = case_list()
    if not ARGS.ref_dir:
        die("--ref-dir is required for reference-multi", 2)
    os.makedirs(ARGS.ref_dir, exist_ok=True)
    ref = reference_fn(defn)
    psuf = _profile_ref_suffix(ARGS.workload_profile, ARGS.zipf_alpha)
    for case in cases:
        c_seed = ARGS.seed + case
        out_path = os.path.join(ARGS.ref_dir, f"ref_case_{case}_{ARGS.mode}_seed_{c_seed}{psuf}.bin")
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            continue
        wl = load_workload(case)
        try:
            inputs, fresh = build_inputs(defn, wl, c_seed)
            _apply_fi_skew_profile(inputs, c_seed, ARGS.workload_profile, ARGS.zipf_alpha)
        except Exception as exc:
            is_oom, _, oom_msg = classify_oom_exception(exc, "inputs")
            if is_oom:
                die(oom_msg)
            raise
        try:
            bundle = _build_reference_bundle(defn, inputs, fresh, c_seed, ref_fn=ref)
            with torch.no_grad():
                for k, v in query_set_b(defn, wl, fresh, c_seed).items():
                    inputs[k].copy_(v)
                bundle["B"] = [t.detach().cpu() for t in as_tuple(ref(**inputs), defn)]
        except Exception as exc:
            is_oom, _, oom_msg = classify_oom_exception(exc, "reference")
            if is_oom:
                die(oom_msg)
            raise
        tmp_path = f"{out_path}.{os.getpid()}.tmp"
        torch.save(bundle, tmp_path)
        os.replace(tmp_path, out_path)
        del inputs


def compare(name, got, want):
    if got.shape != want.shape:
        return f"{name}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    dt_err = check_reference_locked_dtype(name, got.dtype, want.dtype)
    if dt_err:
        return dt_err
    if got.dtype != want.dtype:
        return f"{name}: dtype {got.dtype} != {want.dtype}"
    if got.device.type != DEVICE:
        return f"{name}: device {got.device} != {DEVICE}"
    if want.dtype in (torch.bool, torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        g_cpu = got.detach().cpu()
        w_cpu = want.detach().cpu()
        if not bool(torch.equal(g_cpu, w_cpu)):
            if "topk_indices" in name.lower() and verify_topk_index_set_parity(g_cpu, w_cpu):
                return None
            bad = g_cpu != w_cpu
            return f"{name}: {int(bad.sum())}/{bad.numel()} discrete elements mismatch (exact zero-tolerance required)"
        return None
    _, ref_atol, ref_rtol = resolve_reference_tolerance(want.dtype, ATOL, RTOL)
    eff_atol = min(float(ATOL), float(ref_atol)) if want.dtype in (torch.float32, torch.float64) else float(ATOL)
    eff_rtol = min(float(RTOL), float(ref_rtol)) if want.dtype in (torch.float32, torch.float64) else float(RTOL)
    g = got.detach().float().cpu()
    w = want.float()
    both_inf = torch.isinf(g) & torch.isinf(w) & (torch.sign(g) == torch.sign(w))
    nan = torch.isnan(g) != torch.isnan(w)
    inf_bad = (torch.isinf(g) != torch.isinf(w)) | (torch.isinf(g) & torch.isinf(w) & (torch.sign(g) != torch.sign(w)))
    diff = (g - w).abs()
    diff[both_inf] = 0
    bad = (diff > eff_atol + eff_rtol * w.abs()) | nan | inf_bad
    bad[both_inf] = False
    if bool(bad.any()):
        return format_float_mismatch_line(name, g, w, diff, bad, inf_bad, eff_atol, eff_rtol, torch)
    return None


def _detect_active_page_slots(inputs):
    """Identify explicit write-slot / page-index tensors for in-place Paged KV or pool updates."""
    slot_vals = None
    for sk in ("write_indices", "slot_mapping", "cache_loc", "write_page_indices"):
        t = inputs.get(sk)
        if torch.is_tensor(t) and t.dtype in (torch.int32, torch.int64) and t.numel() <= 4096:
            slot_vals = [int(x) for x in t.detach().flatten().cpu().tolist() if int(x) >= 0]
            break
    if not slot_vals:
        return {}
    max_slot = max(slot_vals)
    active = {}
    for k, v in inputs.items():
        low = k.lower()
        if (
            torch.is_tensor(v)
            and v.dim() >= 2
            and ("cache" in low or "pool" in low)
            and int(v.shape[0]) > max_slot
        ):
            active[k] = slot_vals
    return active


def _find_stateful_carry_keys(inputs, fresh, defn=None):
    """Find in-place mutable state tensors (e.g. conv_state, rec_state) updated across decode steps.
    When ``defn["outputs"]`` explicitly returns a functional state tensor (e.g. ``new_state`` or
    ``final_state``), input ``state`` / ``initial_state`` is read-only (enforced by ``history_canary``)
    rather than an in-place carry, preserving ``verified_cache`` across resident T2 ABBA pairs.
    """
    out_keys = [ok.lower() for ok in ((defn or {}).get("outputs") or {}).keys()]
    if any(ok in ("new_state", "final_state") or ok.endswith("_state") for ok in out_keys):
        return []
    fresh_set = set(fresh or ())
    out = []
    for k, v in inputs.items():
        if k in fresh_set or not torch.is_tensor(v) or not v.is_floating_point():
            continue
        low = k.lower()
        if low.endswith("_state") or low in ("state", "conv_state", "recurrent_state", "rec_state"):
            out.append(k)
    return out


def _snapshot_history(inputs, fresh, defn=None):
    """Snapshot read-only inputs and inactive KV/pool pages with symmetric active-slot exclusions."""
    writable = list(fresh) + _find_stateful_carry_keys(inputs, fresh, defn=defn)
    active_slots = _detect_active_page_slots(inputs)
    snap = snapshot_readonly_history(inputs, writable_keys=writable, active_page_slots=active_slots)
    return snap, active_slots


def _evaluate_stateful_gates(defn, inputs, fresh, set_a, fn, ref_fn, history_snap, active_slots, carry_init, allow_atomic):
    """Execute MAGOS stateful integrity gates: full-buffer history canary, untimed restored-replay
    idempotence, and K-step unsynchronized continuous step chaining when stateful carries exist."""
    slots = active_slots or {}
    hist_err = verify_readonly_history_intact(inputs, history_snap, active_page_slots=slots)
    carry_keys = list(carry_init.keys())

    def _restore():
        for k, v in set_a.items():
            inputs[k].copy_(v)
        for k, v in carry_init.items():
            inputs[k].copy_(v)

    def _run_once():
        outs = [t.clone() for t in as_tuple(fn(**inputs), defn)]
        _SYNC()
        return outs

    replay_idemp_err = None
    restored_replay_exact = None
    if TL_PROBES_ENABLED:
        replay_idemp_err = verify_restored_replay_idempotence(
            _run_once,
            _restore,
            state_tensors_fn=(lambda: [inputs[k] for k in carry_keys]) if carry_keys else None,
            allow_atomic_tol=allow_atomic,
            atol=ATOL,
            rtol=RTOL,
        )
        restored_replay_exact = (replay_idemp_err is None)
        _restore()

    cont_steps = 0
    cont_passed = None
    cont_err = None
    if TL_PROBES_ENABLED and carry_keys and ref_fn is not None:
        float_fresh = [k for k in fresh if torch.is_tensor(inputs.get(k)) and inputs[k].is_floating_point()]

        def _make_stepper(target_fn):
            def _step(step_idx, state_map, _tok):
                call_in = dict(inputs)
                scale = 1.0 - 0.05 * float(step_idx)
                for fk in float_fresh:
                    call_in[fk] = (set_a[fk].float() * scale).to(set_a[fk].dtype)
                for ck, cv in state_map.items():
                    call_in[ck] = cv.clone()
                outs = [t.clone() for t in as_tuple(target_fn(**call_in), defn)]
                _SYNC()
                next_state = {ck: call_in[ck].detach().clone() for ck in carry_keys}
                return outs, next_state, step_idx

            return _step

        cont_steps, cont_err = verify_continuous_autoregressive_steps(
            _make_stepper(fn),
            _make_stepper(ref_fn),
            {k: v.clone() for k, v in carry_init.items()},
            {k: v.clone() for k, v in carry_init.items()},
            steps=DEFAULT_CONTINUOUS_STEPS,
            atol=ATOL,
            rtol=RTOL,
        )
        cont_passed = cont_err is None
        _restore()

    errs = [e for e in (hist_err, replay_idemp_err, cont_err) if e]
    meta = {
        "history_canary_passed": hist_err is None,
        "continuous_steps_checked": int(cont_steps),
    }
    if restored_replay_exact is not None:
        meta["restored_replay_exact"] = bool(restored_replay_exact)
    if cont_passed is not None:
        meta["continuous_steps_passed"] = bool(cont_passed)
    if errs:
        meta["stateful_error"] = " | ".join(errs)
    return meta, errs


def sample_oracle_pair_scaled(ref_t, out_t):
    exp = ref_t.float().flatten()
    got = out_t.detach().float().cpu().flatten()
    step = max(1, exp.numel() // ORACLE_POINTS)
    raw_e, raw_g = exp[::step].tolist(), got[::step].tolist()
    e_s, g_s = [], []
    max_abs = 0.0
    for ev, gv in zip(raw_e, raw_g):
        e_fin = (ev == ev) and (ev not in (float("inf"), float("-inf")))
        g_fin = (gv == gv) and (gv not in (float("inf"), float("-inf")))
        if not e_fin and not g_fin and (
            (ev == float("inf") and gv == float("inf")) or (ev == float("-inf") and gv == float("-inf"))
        ):
            continue
        if not e_fin:
            e_s.append(0.0)
            g_s.append(None)
        elif not g_fin:
            fe = float(ev)
            if abs(fe) > max_abs:
                max_abs = abs(fe)
            e_s.append(fe)
            g_s.append(None)
        else:
            fe = float(ev)
            if abs(fe) > max_abs:
                max_abs = abs(fe)
            e_s.append(fe)
            g_s.append(float(gv))
    scale = power_of_two_fullscale_divisor(max_abs, str(ref_t.dtype)) if ref_t.is_floating_point() else 1.0
    if scale > 1.0:
        inv = 1.0 / scale
        e_s = [v * inv for v in e_s]
        g_s = [(v * inv if v is not None else None) for v in g_s]
    return e_s, g_s, scale


def sample_oracle_pair(ref_t, out_t):
    e_s, g_s, _ = sample_oracle_pair_scaled(ref_t, out_t)
    return e_s, g_s


def _load_ref(path):
    try:
        return torch.load(path, weights_only=True)
    except TypeError:
        return torch.load(path)


def _run_candidate_checks(defn, inputs, fresh, set_a, set_b, seed, fn, ref, big, sums_before, active_slots=None, prefix="", source_path=None, zipf_alpha=None, cert_cache_dir="", make_room=None):
    """Run candidate across Set A, Set B, algebraic probe, corner CSR buckets, and TensorLean checks.
    Returns (errors, mutated, oracle_doc, stateful_meta)."""
    names = list(defn["outputs"].keys())
    errors = []
    slots = active_slots or {}
    carry_keys = _find_stateful_carry_keys(inputs, fresh, defn=defn)
    carry_init = {k: inputs[k].detach().clone() for k in carry_keys}
    outs_a2 = None
    outs_alg = None
    outs_corner = None
    outs_hl = None
    outs_ni = None
    outs_mk = None
    outs_st = None
    st_can = []
    corner = None
    allow_atomic = resolve_candidate_allow_atomic(
        source_path, fallback_source=getattr(ARGS, "source", None), probes_enabled=TL_PROBES_ENABLED
    )

    with torch.no_grad():
        for k, v in set_a.items():
            inputs[k].copy_(v)
        try:
            raw_outs_a = as_tuple(fn(**inputs), defn)
            _SYNC()
        except Exception as exc:
            is_oom, _, oom_msg = classify_oom_exception(exc, "candidate")
            if is_oom:
                die(oom_msg)
            raise
        out_layouts = defn.get("output_layouts") or ()
        layout_err = check_output_layouts(raw_outs_a, out_layouts)
        if layout_err:
            errors.append(f"{prefix}{layout_err}")
        writable_set = set(fresh) | set(carry_keys)
        readonly_bufs = [v for k, v in inputs.items() if k not in writable_set and torch.is_tensor(v)]
        alias_err = check_storage_disjoint(raw_outs_a, readonly_bufs, label="candidate_output[A]")
        if alias_err:
            errors.append(f"{prefix}{alias_err}")
        outs_a = [t.clone() for t in raw_outs_a]
        del raw_outs_a

        if TL_PROBES_ENABLED:
            outs_a2 = [t.clone() for t in as_tuple(fn(**inputs), defn)]
            _SYNC()

        if "algebraic" in ref:
            alg_ov = build_algebraic_override(inputs, fresh)
            if alg_ov is not None:
                outs_alg = [t.clone() for t in eval_with_override(fn, defn, inputs, alg_ov)]
                _SYNC()

        if "corner" in ref:
            corner = build_corner_csr_override(
                inputs, seed, expand_single_batch=bool(ref.get("corner_expand", True))
            )
            if corner is not None:
                outs_corner = [t.clone() for t in eval_with_override(fn, defn, inputs, corner["overrides"])]
                _SYNC()

        if TL_PROBES_ENABLED and "high_logit" in ref:
            hl_ov = build_high_logit_override(inputs, fresh)
            if hl_ov is not None:
                try:
                    outs_hl = [t.clone() for t in eval_with_override(fn, defn, inputs, hl_ov)]
                    _SYNC()
                except Exception as exc:
                    errors.append(f"{prefix}[high_logit] runtime error: {exc}")

        if TL_PROBES_ENABLED and "neginf_mask" in ref:
            ni_ov = build_masked_neginf_override(inputs)
            if ni_ov is not None:
                try:
                    outs_ni = [t.clone() for t in eval_with_override(fn, defn, inputs, ni_ov)]
                    _SYNC()
                except Exception as exc:
                    errors.append(f"{prefix}[neginf_mask] runtime error: {exc}")

        if TL_PROBES_ENABLED and "masked_kv_nan" in ref:
            mk_ov = build_masked_kv_nan_hole_override(inputs)
            if mk_ov is not None:
                try:
                    outs_mk = [t.clone() for t in eval_with_override(fn, defn, inputs, mk_ov)]
                    _SYNC()
                except Exception as exc:
                    errors.append(f"{prefix}[masked_kv_nan] runtime error: {exc}")

        if TL_PROBES_ENABLED and ref.get("strided_supported"):
            st_ov, st_can = build_strided_view_override(inputs)
            if st_ov:
                try:
                    outs_st = [t.clone() for t in eval_with_override(fn, defn, inputs, st_ov)]
                    _SYNC()
                except Exception as exc:
                    errors.append(f"{prefix}[strided_view] runtime error: {exc}")

        outs_skew = None
        if "skew_probe" in ref:
            eff_alpha = float(ARGS.zipf_alpha if zipf_alpha is None else zipf_alpha)
            sk_tag, sk_ov = _build_fi_skew_probe(inputs, seed, zipf_alpha=eff_alpha)
            if sk_ov is not None:
                try:
                    outs_skew = [t.clone() for t in eval_with_override(fn, defn, inputs, sk_ov)]
                    _SYNC()
                except Exception as exc:
                    errors.append(f"{prefix}[{sk_tag or 'skew_probe'}] runtime error: {exc}")

        for k, v in set_b.items():
            inputs[k].copy_(v)
        try:
            raw_outs_b = as_tuple(fn(**inputs), defn)
            _SYNC()
        except Exception as exc:
            is_oom, _, oom_msg = classify_oom_exception(exc, "candidate")
            if is_oom:
                die(oom_msg)
            raise
        layout_err_b = check_output_layouts(raw_outs_b, out_layouts)
        if layout_err_b:
            errors.append(f"{prefix}[B] {layout_err_b}")
        alias_err_b = check_storage_disjoint(raw_outs_b, readonly_bufs, label="candidate_output[B]")
        if alias_err_b:
            errors.append(f"{prefix}[B] {alias_err_b}")
        outs_b = [t.clone() for t in raw_outs_b]
        del raw_outs_b

        for k, v in set_a.items():
            inputs[k].copy_(v)

    mutated = [
        k for k, want_digest in sums_before.items()
        if k in inputs and bitwise_tensor_digest(inputs[k], exclude_first_dim_indices=slots.get(k)) != want_digest
    ]
    stateful_meta, stateful_errs = _evaluate_stateful_gates(
        defn,
        inputs,
        fresh,
        set_a,
        fn,
        reference_fn(defn) if carry_keys else None,
        sums_before,
        slots,
        carry_init,
        allow_atomic,
    )
    hist_errs = [e for e in stateful_errs if "history_canary" in e]
    other_stateful_errs = [e for e in stateful_errs if "history_canary" not in e]
    if hist_errs:
        errors.extend(f"{prefix}{e}" for e in hist_errs)

    if len(outs_a) != len(names):
        errors.append(f"{prefix}candidate returned {len(outs_a)} outputs, definition has {len(names)} ({names})")
    else:
        for tag, outs, wants in (("A", outs_a, ref["A"]), ("B", outs_b, ref["B"])):
            if len(outs) != len(names):
                errors.append(f"{prefix}[{tag}] returned {len(outs)} outputs, expected {len(names)}")
                continue
            for i, n in enumerate(names):
                e = compare(f"{prefix}{n}[{tag}]", outs[i], wants[i])
                if e:
                    errors.append(e)
        errors.extend(
            verify_flashinfer_certified_gate(
                defn, inputs, set_a, outs_a, fn, as_tuple,
                ref_outs_a=ref["A"], seed=seed, cache_dir=cert_cache_dir,
                allow_atomic=allow_atomic, probes_enabled=TL_PROBES_ENABLED, prefix=prefix, make_room=make_room,
            )
        )

    if other_stateful_errs:
        errors.extend(f"{prefix}{e}" for e in other_stateful_errs)
    if TL_PROBES_ENABLED and outs_a2 is not None:
        det_err = check_double_run_determinism(outs_a, outs_a2, allow_atomic_tol=allow_atomic, atol=ATOL, rtol=RTOL)
        if det_err:
            errors.append(f"{prefix}[determinism] {det_err}")
    if st_can:
        can_err = verify_strided_canaries(st_can)
        if can_err:
            errors.append(f"{prefix}[strided_view] {can_err}")

    if len(outs_a) == len(names):
        secondary_checks = []
        if outs_alg is not None and "algebraic" in ref:
            secondary_checks.append(("algebraic", outs_alg, ref["algebraic"]))
        if outs_corner is not None and "corner" in ref:
            secondary_checks.append(("corner_buckets", outs_corner, ref["corner"]))
        if outs_hl is not None and "high_logit" in ref:
            secondary_checks.append(("high_logit", outs_hl, ref["high_logit"]))
        if outs_ni is not None and "neginf_mask" in ref:
            secondary_checks.append(("neginf_mask", outs_ni, ref["neginf_mask"]))
        if outs_mk is not None and "masked_kv_nan" in ref:
            secondary_checks.append(("masked_kv_nan", outs_mk, ref["masked_kv_nan"]))
        if outs_st is not None and ref.get("strided_supported"):
            secondary_checks.append(("strided_view", outs_st, ref["A"]))
        if outs_skew is not None and "skew_probe" in ref:
            secondary_checks.append((ref.get("skew_probe_tag") or "skew_probe", outs_skew, ref["skew_probe"]))
        for tag, outs, wants in secondary_checks:
            if len(outs) != len(names):
                errors.append(f"{prefix}[{tag}] returned {len(outs)} outputs, expected {len(names)}")
                continue
            for i, n in enumerate(names):
                e = compare(f"{prefix}{n}[{tag}]", outs[i], wants[i])
                if e:
                    errors.append(e)

    oracle_doc = None
    if len(outs_a) == len(names) and len(outs_b) == len(names):
        oracle_doc = build_oracle_doc(ref, outs_a, outs_b, outs_alg, mutated, corner, defn=defn)
        oracle_doc.update(stateful_meta)
        oracle_doc["storage_alias_free"] = not any("storage_overlap:" in e for e in errors)
        oracle_doc["output_layout_passed"] = not any("output_layout:" in e for e in errors)
    return errors, mutated, oracle_doc, stateful_meta


def cmd_check(defn):
    wl = load_workload(ARGS.case)
    ref = _load_ref(ARGS.ref)
    try:
        inputs, fresh = build_inputs(defn, wl, ARGS.seed)
        _apply_fi_skew_profile(inputs, ARGS.seed, ARGS.workload_profile, ARGS.zipf_alpha)
        set_a = {k: inputs[k].clone() for k in fresh}
        set_b = query_set_b(defn, wl, fresh, ARGS.seed)
    except Exception as exc:
        is_oom, _, oom_msg = classify_oom_exception(exc, "inputs")
        if is_oom:
            die(oom_msg)
        raise
    big = [k for k, v in inputs.items() if torch.is_tensor(v) and k not in fresh]
    sums_before, active_slots = _snapshot_history(inputs, fresh, defn=defn)
    fn = load_candidate()
    errors, _, oracle_doc, _ = _run_candidate_checks(
        defn, inputs, fresh, set_a, set_b, ARGS.seed, fn, ref, big, sums_before,
        active_slots=active_slots, cert_cache_dir=os.path.dirname(os.path.abspath(ARGS.ref)),
    )
    if ARGS.check_graph_capture:
        gc_ok, gc_err, gc_meta = _run_fi_graph_capture_gate(defn, fn, inputs, set_a, set_b)
        if oracle_doc is not None:
            oracle_doc["graph_capture"] = gc_meta
        if not gc_ok:
            errors.append(gc_err)
    if ARGS.oracle_out and oracle_doc is not None:
        with open(ARGS.oracle_out, "w") as f:
            json.dump(oracle_doc, f)
    if errors:
        die("check failed: " + " | ".join(errors))


def _bench_output_sig(res, defn):
    outs = as_tuple(res, defn)
    if not outs:
        return 0.0
    t = outs[0].detach().float().cpu()
    if not bool(torch.isfinite(t).all()):
        return float("nan")
    return float(t.sum().item())


def cold_timing(mode):
    """One rule for the resident worker and the isolated bench commands; unset means cold."""
    return (mode or "cold") == "cold"


# An idle GPU runs short kernels up to 2x slower until it has been under load for a while: on the RX 7900 XTX
# one idle second doubled a 0.5 ms kernel. A campaign leaves the GPU idle while the model thinks, so every
# timing path loads it first. The load is unrelated to the candidate, so both sides of a pair get the same one.
def _bench_output_sig_async(res, defn):
    outs = as_tuple(res, defn)
    if not outs or not torch.is_tensor(outs[0]):
        return None
    return outs[0].detach().float().sum()


def preload_gpu(flush, fn, inputs, cold, sink):
    """Load the GPU right before the samples. These flushes are not in pre_call_flushes, which must equal
    the sample count (validate_cold_protocol in crates/karsi-core)."""
    # The load evicts the inputs; in warm mode one more warm-up call brings them back.
    preload_gpu_steady(flush, sink, rewarm_fn=None if cold else lambda: fn(**inputs), sync_fn=_SYNC, torch_mod=torch)


def measure_fi_sync_wall_us(
    fn,
    inputs,
    fresh,
    set_a,
    set_b,
    flush,
    flush_sink,
    cold: bool,
    samples: int,
    gpu_med_us: float,
    host_call_us,
) -> float:
    """Measure true synchronized single-call host+device wall latency in microseconds
    with matched cold L2 read-only eviction outside the timed window."""
    floor = max(float(gpu_med_us), exact_median_us(host_call_us))
    if int(samples) <= 0:
        return floor

    def next_query(w):
        src = set_a if w % 2 == 0 else set_b
        for k in fresh:
            inputs[k].copy_(src[k])

    wall = measure_synchronized_wall_us(
        lambda: fn(**inputs),
        cold=cold,
        flush_buf=flush,
        sink=flush_sink,
        reps=1 if gpu_med_us >= 50_000.0 else 2 if gpu_med_us >= 10_000.0 else min(int(samples), 3),
        prepare_fn=next_query,
        sync_fn=_SYNC,
        torch_mod=torch,
    )
    return max(wall, floor)


def cmd_bench(defn):
    wl = load_workload(ARGS.case)
    try:
        inputs, fresh = build_inputs(defn, wl, ARGS.seed)
        _apply_fi_skew_profile(inputs, ARGS.seed, ARGS.workload_profile, ARGS.zipf_alpha)
        set_a = {k: inputs[k].clone() for k in fresh}
        set_b = query_set_b(defn, wl, fresh, ARGS.seed)
        set_warm = _draw_fresh_set(defn, wl, fresh, ARGS.seed + warmup_seed_offset())
    except Exception as exc:
        is_oom, _, oom_msg = classify_oom_exception(exc, "inputs")
        if is_oom:
            die(oom_msg)
        raise
    bench_hist_snap, bench_active_slots = _snapshot_history(inputs, fresh, defn=defn)
    fn = load_candidate()
    gc_meta = None
    gc_err = None
    if ARGS.check_graph_capture:
        gc_ok, gc_err, gc_meta = _run_fi_graph_capture_gate(defn, fn, inputs, set_a, set_b)
        if not gc_ok:
            print(json.dumps({"samples_us": [], "pre_call_flushes": 0, "graph_capture": gc_meta, "graph_capture_passed": False, "error_stage": "graph_capture", "check_stderr": gc_err}))
            die(gc_err)
    flush, flush_sink = alloc_clean_l2_flush(ARGS.flush_bytes, device=DEVICE, torch_mod=torch)
    n_samples = max(int(ARGS.samples), 0)
    event_pairs = [(_EVENT(enable_timing=True), _EVENT(enable_timing=True)) for _ in range(n_samples)]
    samples = []
    diverged_err = None
    with torch.no_grad():
        for _ in range(3):  # warm-up on disjoint warmup seed so output caches never hit timed inputs
            for k in fresh:
                inputs[k].copy_(set_warm[k])
            try:
                fn(**inputs)
            except Exception as exc:
                is_oom, _, oom_msg = classify_oom_exception(exc, "candidate")
                if is_oom:
                    die(oom_msg)
                raise
        _SYNC()
        warm_sig_dev = None
        last_sig_dev = None
        warm_sig_host = None
        last_sig_host = None
        cold = cold_timing(ARGS.timing_mode)
        preload_gpu(flush, fn, inputs, cold, flush_sink)
        flushes = 0
        host_call_us = []
        for s, (ev0, ev1) in enumerate(event_pairs):
            src = set_a if s % 2 == 0 else set_b
            for k in fresh:
                inputs[k].copy_(src[k])
            if cold:
                flush_l2_readonly(flush, flush_sink, torch_mod=torch)
                flushes += 1
            else:
                queue_stream_busy_guard(torch_mod=torch)
            _RECORD(ev0)
            ht0 = time.perf_counter()
            try:
                res = fn(**inputs)
            except Exception as exc:
                is_oom, _, oom_msg = classify_oom_exception(exc, "candidate")
                if is_oom:
                    die(oom_msg)
                raise
            host_call_us.append((time.perf_counter() - ht0) * 1e6)
            _RECORD(ev1)
            if s == 0:
                warm_sig_dev = _bench_output_sig_async(res, defn)
                if warm_sig_dev is None:
                    warm_sig_host = _bench_output_sig(res, defn)
            elif s == n_samples - 1 and (s % 2 == 0):
                last_sig_dev = _bench_output_sig_async(res, defn)
                if last_sig_dev is None:
                    last_sig_host = _bench_output_sig(res, defn)
        _SYNC()
        samples = [float(_ELAPSED(ev0, ev1)) * 1000.0 for ev0, ev1 in event_pairs]
        gpu_med_us = exact_median_us(samples)
        if n_samples >= 3 and ((n_samples - 1) % 2 == 0):
            if warm_sig_dev is not None and last_sig_dev is not None:
                warm_sig = float(warm_sig_dev.item())
                last_sig = float(last_sig_dev.item())
            else:
                warm_sig = warm_sig_host
                last_sig = last_sig_host
            if warm_sig is not None and last_sig is not None:
                if (last_sig != last_sig) or (warm_sig != warm_sig) or abs(last_sig - warm_sig) > 1e-2 * (1.0 + abs(warm_sig)):
                    diverged_err = f"post_bench_replay: bench output diverged across Set A trials (first={warm_sig:.6g} last={last_sig:.6g})"
        try:
            wall_med_us = measure_fi_sync_wall_us(
                fn, inputs, fresh, set_a, set_b, flush, flush_sink, cold, n_samples, gpu_med_us, host_call_us
            )
        except Exception as exc:
            is_oom, _, oom_msg = classify_oom_exception(exc, "candidate")
            if is_oom:
                die(oom_msg)
            raise
    replay_err = diverged_err or run_post_bench_replay(defn, wl, inputs, fresh, ARGS.seed, fn, case_id=ARGS.case)
    hist_err = verify_readonly_history_intact(inputs, bench_hist_snap, active_page_slots=bench_active_slots)
    payload = {
        "samples_us": samples,
        "gpu_event_us": gpu_med_us,
        "wall_us": wall_med_us,
        "pre_call_flushes": flushes,
        "history_canary_passed": hist_err is None,
        "workload_profile": ARGS.workload_profile,
    }
    if gc_meta is not None:
        payload["graph_capture"] = gc_meta
        payload["graph_capture_passed"] = bool(gc_meta.get("passed"))
    if hist_err:
        payload["stateful_error"] = hist_err
    if replay_err:
        payload["replay_failed"] = True
        payload["replay_error"] = replay_err
    print(json.dumps(payload))


def bytes_moved(defn, wl, inputs, outs):
    """Lower bound on DRAM traffic: gathered valid KV rows + small inputs + outputs."""
    total = 0
    idx_valid = None
    idx_max = 0
    for k, v in inputs.items():
        if torch.is_tensor(v) and v.dtype in (torch.int32, torch.int64) and v.dim() >= 1 and "indices" in k:
            valid_mask = v >= 0
            vc = int(valid_mask.sum().item())
            mx = int(v[valid_mask].max().item()) if vc > 0 else 0
            idx_valid = vc if idx_valid is None else max(idx_valid, vc)
            idx_max = max(idx_max, mx)
    for k, v in inputs.items():
        if not torch.is_tensor(v):
            continue
        if v.numel() > FRESH_NUMEL_MAX and idx_valid is not None and v.dim() >= 2:
            if v.dim() >= 3 and (idx_max >= int(v.shape[0]) or "page" in k or "cache" in k):
                row = int(v.shape[-1]) * int(v.element_size())
            else:
                row = int(v[0].numel()) * int(v.element_size())
            total += min(int(v.numel()) * int(v.element_size()), idx_valid * row)
        else:
            total += int(v.numel()) * int(v.element_size())
    for t in outs:
        total += int(t.numel()) * int(t.element_size())
    return total


def _sparse_valid_badge(inputs):
    for k, v in inputs.items():
        if torch.is_tensor(v) and v.dtype in (torch.int32, torch.int64) and v.dim() >= 1 and "indices" in k and v.numel() > 0:
            vc = int((v >= 0).sum().item())
            tot = int(v.numel())
            vf = vc / float(tot)
            if vf < 0.60:
                return f" [sparse_valid={100.0 * vf:.1f}% ({vc}/{tot} >=0)]"
    return ""


def profile_case(defn, case, wl, fn, inputs):
    """Warm median and achieved bandwidth of one case, as one line of text."""
    vendor_active = os.environ.get("KARSI_VENDOR_PROFILER_ACTIVE") == "1"
    cuda_range = os.environ.get("KARSI_CUDA_PROFILER_RANGE") == "1"
    if vendor_active:
        with torch.no_grad():
            as_tuple(fn(**inputs), defn)
            _SYNC()
            if cuda_range and hasattr(torch, "cuda") and torch.cuda.is_available():
                cudart = torch.cuda.cudart()
                cudart.cudaProfilerStart()
                try:
                    as_tuple(fn(**inputs), defn)
                    _SYNC()
                finally:
                    cudart.cudaProfilerStop()
            else:
                as_tuple(fn(**inputs), defn)
                _SYNC()
        return f"case {case} axes={wl.get('axes')}: vendor_capture=single_clean_call"
    with torch.no_grad():
        outs = as_tuple(fn(**inputs), defn)
        _SYNC()
        event_pairs = [(_EVENT(enable_timing=True), _EVENT(enable_timing=True)) for _ in range(20)]
        for ev0, ev1 in event_pairs:
            queue_stream_busy_guard(100_000, torch_mod=torch)
            _RECORD(ev0)
            fn(**inputs)
            _RECORD(ev1)
        _SYNC()
        times = [float(_ELAPSED(ev0, ev1)) * 1000.0 for ev0, ev1 in event_pairs]
    times.sort()
    med = times[len(times) // 2]
    nbytes = bytes_moved(defn, wl, inputs, outs)
    gbps = nbytes / (med * 1e-6) / 1e9 if med > 0 else 0.0
    hot = capture_torch_subkernel_hotspots(lambda: fn(**inputs))
    line = (f"case {case} axes={wl.get('axes')}: median {med:.1f}us warm, ~{nbytes/1e6:.2f}MB min traffic"
            f"{_sparse_valid_badge(inputs)}, {gbps:.0f} GB/s ({100*gbps/ARGS.peak_gbps:.0f}% of {ARGS.peak_gbps:.0f} GB/s peak)")
    if hot:
        line += "; " + hot
    return line


def profile_kernels(cache_dir=""):
    """Deduplicated Triton compile_meta and per-kernel metadata in TRITON_CACHE_DIR."""
    parts = []
    seen = set()
    root = cache_dir or os.environ.get("TRITON_CACHE_DIR", "")
    cmeta = extract_triton_compile_metadata(None, root)
    if cmeta:
        parts.append(
            f"compile_meta: n_regs={cmeta.get('n_regs', '-')} n_spills={cmeta.get('n_spills', 0)} shared_bytes={cmeta.get('shared_bytes', 0)}"
        )
    for meta in sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
        try:
            with open(meta) as f:
                m = json.load(f)
        except Exception:
            continue
        if not isinstance(m, dict) or "num_warps" not in m:
            continue
        kline = (f"kernel {m.get('name', '?')}: warps={m.get('num_warps')} stages={m.get('num_stages')} "
                 f"lds={m.get('shared', 0)}B waves_per_eu={m.get('waves_per_eu', '-')}")
        if kline not in seen:
            seen.add(kline)
            parts.append(kline)
    return parts


def cmd_profile(defn):
    wl = load_workload(ARGS.case)
    inputs, _ = build_inputs(defn, wl, ARGS.seed)
    line = profile_case(defn, ARGS.case, wl, load_candidate(), inputs)
    if ARGS.cache_dir:
        export_lowered_ir_artifacts([os.environ.get("TRITON_CACHE_DIR", "")], ARGS.cache_dir)
    print("; ".join([line] + profile_kernels()))


def _load_candidate_from(path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("karsi_candidate_" + hashlib.sha256(path.encode()).hexdigest()[:12], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "run", None)
    if fn is None:
        raise RuntimeError("candidate module does not define run(...)")
    return fn


def environment_protocol(monitor):
    """Same record as the Go noop monitor. This worker cannot read a real GPU monitor, so any
    other backend is reported as a failed reading and T2 rejects the measurement."""
    proto = {"schema": "kernel-agent-rsi-env/v1", "backend": monitor}
    for key in ("before_percent", "after_percent"):
        if monitor == "noop":
            proto[key] = 0
        else:
            proto[key] = None
            proto[key + "_error"] = f"resident worker cannot read monitor {monitor!r}; run T2 without --resident-t2"
    return proto


def ref_identity_digest():
    """Digest of everything that decides a reference output besides case, seed and profile:
    this harness, its rules, the definition, the workload records, safetensors blobs,
    probe toggle and the seed offset of query B."""
    here = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256(str(query_b_seed_offset()).encode())
    tl_flag = os.environ.get("KARSI_DISABLE_TL_PROBES", "0")
    h.update(f"|tl_probes={int(tl_flag != '1')}|".encode())
    for path in (os.path.join(here, "fi_harness.py"), os.path.join(here, "eval_rules.py"),
                 sys.modules["karsi_py_eval"].__file__, ARGS.definition, ARGS.workloads):
        h.update(_sha256_file(path).encode())
    blob_paths = set()
    try:
        with open(ARGS.workloads, encoding="utf-8") as wf:
            for line in wf:
                if not line.strip():
                    continue
                row = json.loads(line)
                wl = row.get("workload", row) if isinstance(row, dict) else {}
                for w in (wl.get("inputs") or {}).values():
                    if isinstance(w, dict) and w.get("type") == "safetensors" and w.get("path"):
                        blob_paths.add(os.path.normpath(os.path.join(ARGS.dataset_root, w["path"])))
    except Exception:
        pass
    for bp in sorted(blob_paths):
        h.update(bp.encode("utf-8"))
        h.update(_sha256_file(bp).encode("utf-8") if os.path.isfile(bp) else b"missing")
    return h.hexdigest()[:16]


def cmd_resident(defn):
    """Persistent JSON-lines worker for T1, and for search-phase T2 with --resident-t2.
    The final champion confirmation always uses isolated subprocesses.

    One request per line, answered by one line with the same ``id``:
      {"case": 6, "seed": S}                  -> {"ok": true, "result": {...}}, inputs from seed S
      {"cases": [6, 40], "seed": S}           -> {"ok": true, "results": {"6": {...}, "40": {...}}}
      {"action": "profile", "cases": [6, 40]} -> {"ok": true, "profile_text": "..."}
    With ``cases``, S is the base seed and each case uses S + case, as in check-multi/bench-multi.
    A failed request is answered with {"ok": false, "error": "..."}.

    Caches torch/ROCm context, workloads, inputs, PyTorch references, and the flush buffer
    across candidates so T1 skips ~1.5-4s of process + ref overhead per candidate/case.
    """
    import collections
    import contextlib
    import traceback

    real_stdout = sys.stdout
    input_cache = collections.OrderedDict()   # (case, seed) -> (wl, inputs, fresh, big, sums_before, active_slots, set_a, set_b, set_warm, nbytes)
    input_cache_bytes = [0]
    max_input_cache_mb = os.environ.get("KARSI_FI_INPUT_CACHE_MAX_MB")
    if max_input_cache_mb:
        max_input_cache_bytes = int(max_input_cache_mb) * 1024 * 1024
    else:
        try:
            total_vram = int(torch.cuda.get_device_properties(0).total_memory)
            # Keep resident LRU cache <= 25% of total GPU VRAM (capped at 8 GiB) so 22-24 GiB GPUs
            # (like NVIDIA L4) always retain >= 16 GiB headroom for reference/FP32 dequant & flush buffers.
            max_input_cache_bytes = min(8192 * 1024 * 1024, max(1024 * 1024 * 1024, total_vram // 4))
        except Exception:
            max_input_cache_bytes = 4096 * 1024 * 1024
    ref_cache = {}     # (case, seed) -> {"A": outs_a, "B": outs_b}
    replay_cache = {}  # (case, seed) -> (rep_set, ref_outs)
    verified_cache = {}  # (src_sha, case, seed) -> (oracle_path, stateful_meta)
    fn_cache = {}      # (src_sha, cache_dir) -> fn; a new cache dir needs its own kernel binaries
    flush_buf = [None, 0, None]
    ref_fn = reference_fn(defn)
    try:
        fp32_fn = fp32_reference_fn(defn)
    except Exception:
        fp32_fn = None
    oracle_dir = os.path.join("/tmp", "karsi-resident-oracle")
    # Version resident on-disk reference cache by input-generator version ("rng_v2_chunk32m")
    # so RNG / definition changes never collide with stale reference outputs from earlier runs.
    ref_id_tag = ref_identity_digest()
    ref_disk_dir = os.path.join("/tmp", "karsi-fi-ref-cache-v2", defn.get("name", "fi_op"), ref_id_tag)
    os.makedirs(oracle_dir, exist_ok=True)
    os.makedirs(ref_disk_dir, exist_ok=True)

    def _evict_input_key(k):
        old = input_cache.pop(k, None)
        for rk in [rk for rk in list(replay_cache.keys()) if rk == k or (isinstance(rk, tuple) and len(rk) == 2 and rk[0] == k)]:
            replay_cache.pop(rk, None)
        if old is not None:
            input_cache_bytes[0] = max(0, input_cache_bytes[0] - old[9])

    def _drop_other_cases(key):
        """Free the GPU memory of every case but one. The dropped inputs are built again when they are needed."""
        for other in [k for k in input_cache if k != key]:
            _evict_input_key(other)
        torch.cuda.empty_cache()

    def _res_key(case, seed, req=None):
        prof = (req or {}).get("workload_profile") or ARGS.workload_profile
        alpha = float((req or {}).get("zipf_alpha") or ARGS.zipf_alpha)
        return (case, seed, prof, alpha) if prof != "standard" else (case, seed)

    def get_case_data(case, seed, req=None):
        prof = (req or {}).get("workload_profile") or ARGS.workload_profile
        alpha = float((req or {}).get("zipf_alpha") or ARGS.zipf_alpha)
        psuf = _profile_ref_suffix(prof, alpha)
        key = _res_key(case, seed, req)
        if key in input_cache:
            input_cache.move_to_end(key)
        else:
            wl = load_workload(case)
            inputs, fresh = build_inputs(defn, wl, seed)
            _apply_fi_skew_profile(inputs, seed, prof, alpha)
            big = [k for k, v in inputs.items() if torch.is_tensor(v) and k not in fresh]
            sums_before, active_slots = _snapshot_history(inputs, fresh, defn=defn)
            set_a = {k: inputs[k].clone() for k in fresh}
            set_b = query_set_b(defn, wl, fresh, seed)
            set_warm = _draw_fresh_set(defn, wl, fresh, seed + warmup_seed_offset())
            entry_b = sum(int(v.numel() * v.element_size()) for d in (inputs, set_a, set_b, set_warm) for v in d.values() if torch.is_tensor(v))
            while len(input_cache) >= 1 and (input_cache_bytes[0] + entry_b > max_input_cache_bytes):
                ev_k, evicted = input_cache.popitem(last=False)
                for rk in [rk for rk in list(replay_cache.keys()) if rk == ev_k or (isinstance(rk, tuple) and len(rk) == 2 and rk[0] == ev_k)]:
                    replay_cache.pop(rk, None)
                input_cache_bytes[0] = max(0, input_cache_bytes[0] - evicted[9])
                del evicted
            torch.cuda.empty_cache()
            input_cache[key] = (wl, inputs, fresh, big, sums_before, active_slots, set_a, set_b, set_warm, entry_b)
            input_cache_bytes[0] += entry_b
        if key not in ref_cache:
            disk_ref = os.path.join(ref_disk_dir, f"ref_case_{case}_seed_{seed}{psuf}.pt")
            loaded = None
            if os.path.exists(disk_ref) and os.path.getsize(disk_ref) > 0:
                try:
                    loaded = _load_ref(disk_ref)
                except Exception:
                    loaded = None
            if loaded is not None:
                ref_cache[key] = loaded
            else:
                # Heavy-weight workloads (>=256 MiB inputs, e.g. 1.4 GiB FP8 MoE) need full GPU headroom
                # when dequantizing FP32 reference weights on a cold disk cache miss.
                if input_cache[key][9] >= 256 * 1024 * 1024 and len(input_cache) > 1:
                    _drop_other_cases(key)
                _, inputs, fresh, _, _, _, set_a, set_b, _, _ = input_cache[key]
                for k in fresh:
                    inputs[k].copy_(set_a[k])
                bundle = _build_reference_bundle(
                    defn, inputs, fresh, seed, ref_fn=ref_fn, fp32_fn=fp32_fn,
                    workload_profile=prof, zipf_alpha=alpha,
                )
                with torch.no_grad():
                    for k in fresh:
                        inputs[k].copy_(set_b[k])
                    bundle["B"] = [t.detach().cpu() for t in as_tuple(ref_fn(**inputs), defn)]
                    for k in fresh:
                        inputs[k].copy_(set_a[k])
                torch.cuda.empty_cache()
                ref_cache[key] = bundle
                try:
                    tmp_r = f"{disk_ref}.{os.getpid()}.tmp"
                    torch.save(bundle, tmp_r)
                    os.replace(tmp_r, disk_ref)
                except Exception:
                    pass
        return input_cache[key], ref_cache[key]

    def get_replay_data(case, seed, wl, inputs, fresh, req=None):
        prof = (req or {}).get("workload_profile") or ARGS.workload_profile
        alpha = float((req or {}).get("zipf_alpha") or ARGS.zipf_alpha)
        psuf = _profile_ref_suffix(prof, alpha)
        rep_off = replay_seed_offset()
        base_key = _res_key(case, seed, req)
        key = (base_key, rep_off)
        if key not in replay_cache:
            rep_set = query_set_replay(defn, wl, fresh, seed)
            disk_rep = os.path.join(ref_disk_dir, f"replay_case_{case}_seed_{seed}_off_{rep_off}{psuf}.pt")
            ref_outs = None
            if os.path.exists(disk_rep) and os.path.getsize(disk_rep) > 0:
                try:
                    ref_outs = _load_ref(disk_rep)
                except Exception:
                    ref_outs = None
            if ref_outs is None:
                with torch.no_grad():
                    for k, v in rep_set.items():
                        inputs[k].copy_(v)
                    ref_outs = [t.detach().cpu() for t in as_tuple(ref_fn(**inputs), defn)]
                    _SYNC()
                torch.cuda.empty_cache()
                try:
                    tmp_rp = f"{disk_rep}.{os.getpid()}.tmp"
                    torch.save(ref_outs, tmp_rp)
                    os.replace(tmp_rp, disk_rep)
                except Exception:
                    pass
            replay_cache[key] = (rep_set, ref_outs)
        return replay_cache[key]

    def open_source(req):
        """Point the Triton cache at this source. Returns (source sha, cache dir)."""
        src_sha = _sha256_file(req["source_path"])
        req_cache = req.get("cache_dir") or ""
        if req_cache:
            cache_dir = os.path.join(req_cache, "triton")
        else:
            cache_dir = os.path.join("/tmp", "karsi-triton-res-" + src_sha[:16])
        os.environ["TRITON_CACHE_DIR"] = cache_dir
        return src_sha, cache_dir

    def get_fn(req, src_sha, cache_dir):
        key = (src_sha, cache_dir)
        if key not in fn_cache:
            fn_cache[key] = _load_candidate_from(req["source_path"])
        return fn_cache[key]

    def profile(req):
        base = int(req.get("seed") or ARGS.seed)
        src_sha, triton_dir = open_source(req)
        fn = get_fn(req, src_sha, triton_dir)
        lines = []
        for case in [int(c) for c in req.get("cases") or []]:
            (wl, inputs, fresh, _, _, _, set_a, _, _, _), _ = get_case_data(case, base + case)
            for k in fresh:
                inputs[k].copy_(set_a[k])
            lines.append(profile_case(defn, case, wl, fn, inputs))
        if not lines:
            raise ValueError("profile needs a non-empty cases list")
        req_cache = req.get("cache_dir") or ""
        if req_cache:
            export_lowered_ir_artifacts([triton_dir], req_cache)
        return "\n".join(lines + profile_kernels(triton_dir))

    def measure(req, cases):
        """Measure [(case, seed)] with fail-fast short-circuit on compile/OOM or >=2 check errors."""
        src_sha, cache_dir = open_source(req)
        out = {}
        check_fails = 0
        abort_template = None
        for case, seed in cases:
            if abort_template is not None:
                out[case] = dict(abort_template)
                continue
            r_one = measure_case(req, case, seed, src_sha, cache_dir)
            out[case] = r_one
            if not r_one.get("correct", False):
                try:
                    _SYNC()
                except Exception:
                    pass
                st = str(r_one.get("error_stage") or "")
                check_fails += 1
                if st in ("compile", "candidate_oom", "stateful_integrity") or check_fails >= 2:
                    abort_template = {
                        "source_sha256": src_sha,
                        "correct": False,
                        "compile_ok": r_one.get("compile_ok", False),
                        "error_stage": st or "check",
                        "cache_dir": cache_dir,
                    }
                    if r_one.get("compile_stderr"):
                        abort_template["compile_stderr"] = f"skipped after case {case} {st} failure: " + str(r_one["compile_stderr"])[:1200]
                    if r_one.get("check_stderr"):
                        abort_template["check_stderr"] = f"skipped after case {case} {st} failure: " + str(r_one["check_stderr"])[:1200]
        # Sign after the last case: each case may compile more kernels, and a signature taken
        # in between would look like a changed binary in the next request.
        if any(r.get("compile_ok") for r in out.values()):
            with open(req["source_path"]) as f:
                sig = hashlib.sha256(artifact_doc(f.read(), kernel_binaries()).encode()).hexdigest()
            for r in out.values():
                if r.get("compile_ok"):
                    r["native_signature"] = sig
        return out

    def measure_case(req, case, seed, src_sha, cache_dir):
        samples = max(1, int(req.get("samples") or 4))
        flush_bytes = int(req.get("flush_bytes") or ARGS.flush_bytes)
        cold = cold_timing(req.get("timing_mode"))
        want_gc = bool(req.get("check_graph_capture") or ARGS.check_graph_capture)
        prof = req.get("workload_profile") or ARGS.workload_profile
        alpha = float(req.get("zipf_alpha") or ARGS.zipf_alpha)
        psuf = _profile_ref_suffix(prof, alpha)
        key_c = _res_key(case, seed, req)

        try:
            fn = get_fn(req, src_sha, cache_dir)
        except Exception:
            return {
                "source_sha256": src_sha,
                "correct": False,
                "compile_ok": False,
                "compile_stderr": traceback.format_exc()[-4000:],
                "error_stage": "compile",
                "cache_dir": cache_dir,
            }

        (wl, inputs, fresh, big, sums_before, active_slots, set_a, set_b, set_warm, _), ref = get_case_data(case, seed, req=req)
        has_stateful_slots = bool(active_slots or _find_stateful_carry_keys(inputs, fresh, defn=defn))
        ver_key = (src_sha, key_c, want_gc)
        if not has_stateful_slots and ver_key in verified_cache:
            oracle_path, stateful_meta = verified_cache[ver_key]
        else:
            try:
                errors, mutated, oracle_doc, stateful_meta = _run_candidate_checks(
                    defn,
                    inputs,
                    fresh,
                    set_a,
                    set_b,
                    seed,
                    fn,
                    ref,
                    big,
                    sums_before,
                    active_slots=active_slots,
                    source_path=req.get("source_path"),
                    zipf_alpha=alpha,
                    cert_cache_dir=ref_disk_dir,
                    make_room=lambda: _drop_other_cases(key_c),
                )
            except Exception:
                _evict_input_key(key_c)
                return {
                    "source_sha256": src_sha,
                    "correct": False,
                    "compile_ok": False,
                    "compile_stderr": traceback.format_exc()[-4000:],
                    "error_stage": "compile",
                    "cache_dir": cache_dir,
                }

            gc_failed = False
            if want_gc and not errors:
                gc_ok, gc_err, gc_meta = _run_fi_graph_capture_gate(defn, fn, inputs, set_a, set_b)
                stateful_meta = dict(stateful_meta)
                stateful_meta["graph_capture_passed"] = bool(gc_ok)
                stateful_meta["graph_capture"] = gc_meta
                if not gc_ok:
                    gc_failed = True
                    errors.append(gc_err)

            if mutated or has_stateful_slots:
                _evict_input_key(key_c)

            oracle_path = ""
            if oracle_doc is not None:
                op_tag = f"{defn.get('name', 'fi_op')}_{ref_id_tag}"
                oracle_path = os.path.join(oracle_dir, f"{op_tag}_{src_sha[:16]}_c{case}_s{seed}{psuf}.json")
                with open(oracle_path, "w") as f:
                    json.dump(oracle_doc, f)

            if errors:
                joined_err = " | ".join(errors)[:4000]
                err_stage = "graph_capture" if gc_failed else ("stateful_integrity" if stateful_meta.get("stateful_error") else "check")
                err_res = {
                    "source_sha256": src_sha,
                    "correct": False,
                    "compile_ok": True,
                    "check_stderr": joined_err,
                    "error_stage": err_stage,
                    "cache_dir": cache_dir,
                    "oracle_out_path": oracle_path,
                }
                err_res.update(stateful_meta)
                return err_res
            if not has_stateful_slots and not mutated:
                verified_cache[ver_key] = (oracle_path, dict(stateful_meta))

        need_elems = max(flush_bytes // 4, 1)
        if flush_buf[0] is None or flush_buf[1] != need_elems:
            flush_buf[0], flush_buf[2] = alloc_clean_l2_flush(flush_bytes, device=DEVICE, torch_mod=torch)
            flush_buf[1] = need_elems
        flush, flush_sink = flush_buf[0], flush_buf[2]
        event_pairs = [(_EVENT(enable_timing=True), _EVENT(enable_timing=True)) for _ in range(max(int(samples), 0))]
        with torch.no_grad():
            for _ in range(2):
                for k in fresh:
                    inputs[k].copy_(set_warm[k])
                fn(**inputs)
            _SYNC()
            preload_gpu(flush, fn, inputs, cold, flush_sink)
            host_call_us = []
            for s, (ev0, ev1) in enumerate(event_pairs):
                src_set = set_a if s % 2 == 0 else set_b
                for k in fresh:
                    inputs[k].copy_(src_set[k])
                if cold:
                    flush_l2_readonly(flush, flush_sink, torch_mod=torch)
                else:
                    queue_stream_busy_guard(torch_mod=torch)
                _RECORD(ev0)
                ht0 = time.perf_counter()
                fn(**inputs)
                host_call_us.append((time.perf_counter() - ht0) * 1e6)
                _RECORD(ev1)
            _SYNC()
            times = [float(_ELAPSED(ev0, ev1)) * 1000.0 for ev0, ev1 in event_pairs]
            med_us = exact_median_us(times)
            wall_med_us = measure_fi_sync_wall_us(
                fn, inputs, fresh, set_a, set_b, flush, flush_sink, cold, samples, med_us, host_call_us
            )

        cached_rep = get_replay_data(case, seed, wl, inputs, fresh, req=req) if not has_stateful_slots else None
        replay_err = run_post_bench_replay(defn, wl, inputs, fresh, seed, fn, ref_fn=ref_fn, cached_replay=cached_rep)
        bench_hist_err = verify_readonly_history_intact(inputs, sums_before, active_page_slots=active_slots)
        if bench_hist_err:
            verified_cache.pop(ver_key, None)
            _evict_input_key(key_c)
        for k in fresh:
            inputs[k].copy_(set_a[k])
        if bench_hist_err:
            stateful_meta = dict(stateful_meta)
            stateful_meta["history_canary_passed"] = False
            prev_se = stateful_meta.get("stateful_error", "")
            stateful_meta["stateful_error"] = f"{prev_se} | {bench_hist_err}".strip(" |")

        res = {
            "source_sha256": src_sha,
            "correct": (replay_err is None) and (bench_hist_err is None),
            "compile_ok": True,
            "samples_us": times,
            "median_us": med_us,
            "gpu_event_us": med_us,
            "wall_us": wall_med_us,
            "cache_dir": cache_dir,
            "oracle_out_path": oracle_path,
            "cold_protocol": {
                "schema": "kernel-agent-rsi-cold/v1",
                "flush_bytes": flush_bytes,
                "samples": len(times),
                "pre_call_flushes": len(times),
                "aggregation": "median",
            } if cold else None,
            "environment_protocol": environment_protocol(req.get("monitor") or "noop"),
        }
        res.update(stateful_meta)
        res.update(extract_triton_compile_metadata(None, cache_dir))
        if bench_hist_err is not None:
            res["error_stage"] = "stateful_integrity"
            res["check_stderr"] = bench_hist_err[:4000]
        elif replay_err is not None:
            res["error_stage"] = "post_bench_replay"
            res["check_stderr"] = replay_err[:4000]
        return res

    def answer(req):
        seed = int(req.get("seed") or ARGS.seed)
        if req.get("action") == "profile":
            return {"profile_text": profile(req)}
        if req.get("cases"):
            results = measure(req, [(int(c), seed + int(c)) for c in req["cases"]])
            return {"results": {str(c): r for c, r in results.items()}}
        case = int(req["case"])
        return {"result": measure(req, [(case, seed)])[case]}

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = 0
        try:
            req = json.loads(line)
            req_id = req.get("id", 0)
            with contextlib.redirect_stdout(sys.stderr):
                body = answer(req)
            resp = {"id": req_id, "ok": True, **body}
        except (Exception, SystemExit):  # die() and a candidate's sys.exit() must not end the worker
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            resp = {"id": req_id, "ok": False, "error": traceback.format_exc()[-2000:]}
        real_stdout.write(json.dumps(resp) + "\n")
        real_stdout.flush()


def tensor_stats(name, t):
    """Shape, stride and value facts of one input; CSR-style pointers also get their row lengths."""
    out = {"name": name, "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""), "stride": list(t.stride()), "numel": t.numel()}
    if t.numel() == 0:
        return out
    is_fp8 = t.dtype in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e4m3fnuz", None))
    if t.is_floating_point() or is_fp8:
        f = t.float()
        out["valid_fraction"] = float((torch.isfinite(f) & (f != 0)).float().mean())
        out["valid_rule"] = "finite and nonzero"
        out["min"], out["max"] = float(f.min()), float(f.max())
        return out
    else:
        out["valid_fraction"] = float((t >= 0).float().mean())
        out["valid_rule"] = "index >= 0"
        if t.dim() == 1 and t.numel() > 1:
            d = t[1:] - t[:-1]
            if bool((d >= 0).all()) and int(t[0]) == 0:
                d = d.float()
                out["row_length"] = {"min": float(d.min()), "median": float(d.median()), "max": float(d.max()), "mean": float(d.mean())}
            out["consecutive_fraction"] = float((d == 1).float().mean())
    out["min"], out["max"] = float(t.min()), float(t.max())
    return out


def cmd_inspect(defn):
    cases = []
    for case in case_list():
        wl = load_workload(case)
        inputs, fresh = build_inputs(defn, wl, ARGS.seed + case)
        tensors = [tensor_stats(n, v) for n, v in inputs.items() if torch.is_tensor(v)]
        for t in tensors:
            t["synthetic_values"] = wl["inputs"][t["name"]]["type"] == "random"
        cases.append({"case": case, "axes": resolve_axes(defn, wl), "scalars": {n: v for n, v in inputs.items() if not torch.is_tensor(v)}, "tensors": tensors})
        del inputs
    payload = {"cases": cases}
    if cases:
        smallest_case = min(
            cases,
            key=lambda c: sum(int(t.get("numel") or 0) for t in c.get("tensors") or ()),
        )["case"]
        try:
            wl = load_workload(smallest_case)
            probe_inputs, _ = build_inputs(defn, wl, ARGS.seed + smallest_case)
            ref_fn = reference_fn(defn)
            ordered_keys = list(probe_inputs.keys())
            ordered_args = [probe_inputs[k] for k in ordered_keys]
            ref_call_inputs = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in probe_inputs.items()}
            with torch.no_grad():
                ref_outs = list(as_tuple(ref_fn(**ref_call_inputs), defn))
            del ref_call_inputs
            _SYNC()
            shadow_fn = None
            ref_src = str(defn.get("reference") or "")
            if ref_src:
                sh_run = _compile_promoted_shadow_fn(ref_src, "run")
                if sh_run is not None:
                    shadow_fn = lambda arg_list: list(as_tuple(sh_run(**dict(zip(ordered_keys, arg_list))), defn))
            prec_probe = probe_bf16_matmul_precision(
                lambda arg_list: list(as_tuple(ref_fn(**dict(zip(ordered_keys, arg_list))), defn)),
                ordered_args,
                ref_outs,
                shadow_fn,
                atol=ATOL,
                rtol=RTOL,
                seed=ARGS.seed + smallest_case,
                op_id=f"fi:{defn.get('name', 'op')}:inspect:case{smallest_case}",
            )
            adv_checks = [
                "query_A_and_B",
                "read_only_input_immutability",
                "double_run_determinism",
                "certified_interval_fp64",
                "nan_gap_strided_view",
                "nan_gap_inner_stride_view",
                "prime_tail_micro_view",
            ]
            out_names = list((defn.get("outputs") or {}).keys()) or None
            payload["judge_contract"] = build_judge_contract(
                ref_outs,
                atol=ATOL,
                rtol=RTOL,
                adversarial_checks=adv_checks,
                output_names=out_names,
                precision_probe=prec_probe,
                case_id=smallest_case,
            )
            del probe_inputs, ref_outs
            torch.cuda.empty_cache()
        except Exception as exc:
            sys.stderr.write(f"inspect judge_contract skipped: {type(exc).__name__}: {str(exc)[:140]}\n")
    print(json.dumps(payload))


def cmd_check_multi(defn):
    """Check multiple cases in one process (each using seed = ARGS.seed + case_id)."""
    cases = case_list()
    if not ARGS.ref_dir:
        die("--ref-dir is required for check-multi", 2)
    fn = load_candidate()
    all_errors = []
    psuf = _profile_ref_suffix(ARGS.workload_profile, ARGS.zipf_alpha)
    if ARGS.oracle_dir:
        os.makedirs(ARGS.oracle_dir, exist_ok=True)
    for case in cases:
        case_seed = ARGS.seed + case
        wl = load_workload(case)
        ref_path = os.path.join(ARGS.ref_dir, f"ref_case_{case}_{ARGS.mode}_seed_{case_seed}{psuf}.bin")
        ref = _load_ref(ref_path)
        try:
            inputs, fresh = build_inputs(defn, wl, case_seed)
            _apply_fi_skew_profile(inputs, case_seed, ARGS.workload_profile, ARGS.zipf_alpha)
            set_a = {k: inputs[k].clone() for k in fresh}
            set_b = query_set_b(defn, wl, fresh, case_seed)
        except Exception as exc:
            is_oom, _, oom_msg = classify_oom_exception(exc, "inputs")
            if is_oom:
                die(oom_msg)
            raise
        big = [k for k, v in inputs.items() if torch.is_tensor(v) and k not in fresh]
        sums_before, active_slots = _snapshot_history(inputs, fresh, defn=defn)
        errs, _, oracle_doc, _ = _run_candidate_checks(
            defn, inputs, fresh, set_a, set_b, case_seed, fn, ref, big, sums_before,
            active_slots=active_slots, prefix=f"case {case} ", cert_cache_dir=ARGS.ref_dir,
        )
        if ARGS.check_graph_capture:
            gc_ok, gc_err, gc_meta = _run_fi_graph_capture_gate(defn, fn, inputs, set_a, set_b, prefix=f"case {case} ")
            if oracle_doc is not None:
                oracle_doc["graph_capture"] = gc_meta
            if not gc_ok:
                errs.append(gc_err)
        all_errors.extend(errs)
        if ARGS.oracle_dir and oracle_doc is not None:
            op = os.path.join(ARGS.oracle_dir, f"case_{case}_seed_{case_seed}.oracle.json")
            with open(op, "w") as f:
                json.dump(oracle_doc, f)
    if all_errors:
        die("check-multi failed: " + " | ".join(all_errors))


def cmd_bench_multi(defn):
    """Benchmark multiple cases inside ONE fresh isolated process (strict L2 flush + A/B alternation + untimed post-bench replay)."""
    cases = case_list()
    fn = load_candidate()
    ref_fn = reference_fn(defn)
    flush, flush_sink = alloc_clean_l2_flush(ARGS.flush_bytes, device=DEVICE, torch_mod=torch)
    out = {}
    for case in cases:
        case_seed = ARGS.seed + case
        wl = load_workload(case)
        try:
            inputs, fresh = build_inputs(defn, wl, case_seed)
            _apply_fi_skew_profile(inputs, case_seed, ARGS.workload_profile, ARGS.zipf_alpha)
            set_a = {k: inputs[k].clone() for k in fresh}
            set_b = query_set_b(defn, wl, fresh, case_seed)
            set_warm = _draw_fresh_set(defn, wl, fresh, case_seed + warmup_seed_offset())
        except Exception as exc:
            is_oom, _, oom_msg = classify_oom_exception(exc, "inputs")
            if is_oom:
                die(oom_msg)
            raise
        bench_hist_snap, bench_active_slots = _snapshot_history(inputs, fresh, defn=defn)
        gc_meta = None
        if ARGS.check_graph_capture:
            gc_ok, gc_err, gc_meta = _run_fi_graph_capture_gate(defn, fn, inputs, set_a, set_b, prefix=f"case {case} ")
            if not gc_ok:
                die(gc_err)
        samples = []
        flushes = 0
        cold = cold_timing(ARGS.timing_mode)
        event_pairs = [(_EVENT(enable_timing=True), _EVENT(enable_timing=True)) for _ in range(max(int(ARGS.samples), 0))]
        try:
            with torch.no_grad():
                for _ in range(3):
                    for k in fresh:
                        inputs[k].copy_(set_warm[k])
                    fn(**inputs)
                _SYNC()
                preload_gpu(flush, fn, inputs, cold, flush_sink)
                host_call_us = []
                for s, (ev0, ev1) in enumerate(event_pairs):
                    src = set_a if s % 2 == 0 else set_b
                    for k in fresh:
                        inputs[k].copy_(src[k])
                    if cold:
                        flush_l2_readonly(flush, flush_sink, torch_mod=torch)
                        flushes += 1
                    else:
                        queue_stream_busy_guard(torch_mod=torch)
                    _RECORD(ev0)
                    ht0 = time.perf_counter()
                    fn(**inputs)
                    host_call_us.append((time.perf_counter() - ht0) * 1e6)
                    _RECORD(ev1)
                _SYNC()
                samples = [float(_ELAPSED(ev0, ev1)) * 1000.0 for ev0, ev1 in event_pairs]
                gpu_med_us = exact_median_us(samples)
                wall_med_us = measure_fi_sync_wall_us(
                    fn, inputs, fresh, set_a, set_b, flush, flush_sink, cold, ARGS.samples, gpu_med_us, host_call_us
                )
        except Exception as exc:
            is_oom, _, oom_msg = classify_oom_exception(exc, "candidate")
            if is_oom:
                die(oom_msg)
            raise
        replay_err = run_post_bench_replay(defn, wl, inputs, fresh, case_seed, fn, ref_fn=ref_fn, case_id=case)
        hist_err = verify_readonly_history_intact(inputs, bench_hist_snap, active_page_slots=bench_active_slots)
        entry = {
            "samples_us": samples,
            "gpu_event_us": gpu_med_us,
            "wall_us": wall_med_us,
            "pre_call_flushes": flushes,
            "history_canary_passed": hist_err is None,
            "workload_profile": ARGS.workload_profile,
        }
        if gc_meta is not None:
            entry["graph_capture"] = gc_meta
            entry["graph_capture_passed"] = bool(gc_meta.get("passed"))
        if hist_err:
            entry["stateful_error"] = hist_err
        if replay_err:
            entry["replay_failed"] = True
            entry["replay_error"] = replay_err
        out[str(case)] = entry
        del inputs, set_a, set_b
    print(json.dumps({"cases": out}))


def main():
    defn = load_definition()
    if not torch.cuda.is_available():
        die("no GPU visible to torch", 2)
    {
        "compile": cmd_compile,
        "reference": cmd_reference,
        "reference-multi": cmd_reference_multi,
        "check": cmd_check,
        "check-multi": cmd_check_multi,
        "bench": cmd_bench,
        "bench-multi": cmd_bench_multi,
        "profile": cmd_profile,
        "resident": cmd_resident,
        "inspect": cmd_inspect,
    }[ARGS.action](defn)


if __name__ == "__main__":
    main()
