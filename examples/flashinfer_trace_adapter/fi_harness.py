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
  Cache flush before every sample, and per-sample query alternation.

Subcommands: compile | reference | check | check-multi | bench | bench-multi | profile |
resident | describe | inspect. ``inspect`` prints statistics of the real inputs. ``resident`` serves the JSON-lines protocol of internal/adapter/resident.go.
"""
import argparse
import ast
import glob
import hashlib
import json
import os
import sys

ATOL = 1e-2
RTOL = 1e-2
ORACLE_POINTS = 4096
ORACLE_CONFIG = {
    "median_atol": 5e-3,
    "p99_atol": 2e-2,
    "max_atol": 6e-2,
    "min_cosine": 0.999,
    "max_norm_ratio_err": 1e-2,
}
FRESH_NUMEL_MAX = 16 * 1024 * 1024  # random inputs this small are re-drawn for query set B


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["compile", "reference", "check", "check-multi", "bench", "bench-multi", "profile", "resident", "describe", "inspect"])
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
    ap.add_argument("--peak-gbps", type=float, default=960.0)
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
_ALLCLOSE_ABS = torch.abs
DEVICE = "cuda"

DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "int32": torch.int32,
    "int64": torch.int64,
}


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
            dt = DTYPES[spec["dtype"]]
            t = torch.randn(shape, generator=gen, device=DEVICE, dtype=torch.float32).to(dt)
            inputs[name] = t
            if t.numel() <= FRESH_NUMEL_MAX:
                fresh.append(name)
        else:
            die(f"unsupported workload input type {kind!r} for {name}", 2)
    return inputs, fresh


def query_set_b(defn, wl, fresh, seed):
    """Second value set for the small random inputs (the queries), same shapes."""
    axes = resolve_axes(defn, wl)
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed + 7919)
    out = {}
    for name in fresh:
        spec = defn["inputs"][name]
        shape = [axes[s] if isinstance(s, str) else s for s in spec["shape"]]
        out[name] = torch.randn(shape, generator=gen, device=DEVICE, dtype=torch.float32).to(DTYPES[spec["dtype"]])
    return out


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
    exec(compile(defn["reference"], "<definition-reference>", "exec"), ns)  # framework-owned data
    return ns["run"]


def normalized_ast(src):
    tree = ast.parse(src)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree, annotate_fields=False, include_attributes=False)


def kernel_binaries():
    root = os.environ.get("TRITON_CACHE_DIR", "")
    files = []
    for ext in ("*.hsaco", "*.cubin", "*.amdgcn"):
        files += glob.glob(os.path.join(root, "**", ext), recursive=True)
    out = []
    for p in sorted(files):
        with open(p, "rb") as f:
            out.append((os.path.basename(p), hashlib.sha256(f.read()).hexdigest()))
    return out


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
    bins = kernel_binaries()
    with open(ARGS.artifact, "w") as f:
        f.write(artifact_doc(src, bins))
    sys.stderr.write(f"compiled {len(bins)} kernel binaries for cases {case_list()}\n")


def cmd_reference(defn):
    wl = load_workload(ARGS.case)
    inputs, fresh = build_inputs(defn, wl, ARGS.seed)
    ref = reference_fn(defn)
    with torch.no_grad():
        outs_a = [t.detach().cpu() for t in as_tuple(ref(**inputs), defn)]
        for k, v in query_set_b(defn, wl, fresh, ARGS.seed).items():
            inputs[k].copy_(v)
        outs_b = [t.detach().cpu() for t in as_tuple(ref(**inputs), defn)]
    torch.save({"A": outs_a, "B": outs_b}, ARGS.out)


def compare(name, got, want):
    if got.shape != want.shape:
        return f"{name}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    if got.dtype != want.dtype:
        return f"{name}: dtype {got.dtype} != {want.dtype}"
    if got.device.type != DEVICE:
        return f"{name}: device {got.device} != {DEVICE}"
    g = got.detach().float().cpu()
    w = want.float()
    both_inf = torch.isinf(g) & torch.isinf(w) & (torch.sign(g) == torch.sign(w))
    nan = torch.isnan(g) & ~torch.isnan(w)
    diff = (g - w).abs()
    diff[both_inf] = 0
    bad = (diff > ATOL + RTOL * w.abs()) | nan
    bad[both_inf] = False
    if bool(bad.any()):
        idx = int(torch.nonzero(bad.flatten())[0])
        finite = diff[torch.isfinite(diff)]
        mx = float(finite.max()) if finite.numel() else float("nan")
        return (f"{name}: {int(bad.sum())}/{bad.numel()} elements outside atol={ATOL} rtol={RTOL}; "
                f"max_abs_err={mx:.4g}; first bad flat idx {idx}: got {float(g.flatten()[idx]):.5g} want {float(w.flatten()[idx]):.5g}")
    return None


def checksum(t):
    flat = t.flatten()
    step = max(1, flat.numel() // 65536)
    return float(flat[::step].float().sum())


def sample_oracle_pair(ref_t, out_t):
    exp = ref_t.float().flatten()
    got = out_t.detach().float().cpu().flatten()
    step = max(1, exp.numel() // ORACLE_POINTS)
    e_s, g_s = exp[::step].tolist(), got[::step].tolist()
    g_s = [None if (x != x or x in (float("inf"), float("-inf"))) else x for x in g_s]
    return e_s, g_s


def _load_ref(path):
    try:
        return torch.load(path, weights_only=True)
    except TypeError:
        return torch.load(path)


def cmd_check(defn):
    wl = load_workload(ARGS.case)
    ref = _load_ref(ARGS.ref)
    inputs, fresh = build_inputs(defn, wl, ARGS.seed)
    big = [k for k, v in inputs.items() if torch.is_tensor(v) and k not in fresh]
    sums_before = {k: checksum(inputs[k]) for k in big}
    fn = load_candidate()
    names = list(defn["outputs"].keys())
    errors = []
    with torch.no_grad():
        outs_a = [t.clone() for t in as_tuple(fn(**inputs), defn)]
        _SYNC()
        for k, v in query_set_b(defn, wl, fresh, ARGS.seed).items():
            inputs[k].copy_(v)
        outs_b = [t.clone() for t in as_tuple(fn(**inputs), defn)]
        _SYNC()
    mutated = [k for k in big if checksum(inputs[k]) != sums_before[k]]
    if mutated:
        errors.append(f"candidate mutated read-only input(s): {mutated}")
    if len(outs_a) != len(names):
        errors.append(f"candidate returned {len(outs_a)} outputs, definition has {len(names)} ({names})")
    else:
        for i, n in enumerate(names):
            for tag, outs in (("A", outs_a), ("B", outs_b)):
                e = compare(f"{n}[query set {tag}]", outs[i], ref[tag][i])
                if e:
                    errors.append(e)
    if ARGS.oracle_out and len(outs_a) == len(names):
        e_s, g_s = sample_oracle_pair(ref["A"][0], outs_a[0])
        eb_s, gb_s = sample_oracle_pair(ref["B"][0], outs_b[0])
        with open(ARGS.oracle_out, "w") as f:
            json.dump({
                "expected": e_s,
                "output": g_s,
                "expected_b": eb_s,
                "output_b": gb_s,
                "mutated_input": bool(mutated),
                "config": ORACLE_CONFIG,
            }, f)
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


def cmd_bench(defn):
    wl = load_workload(ARGS.case)
    inputs, fresh = build_inputs(defn, wl, ARGS.seed)
    set_a = {k: inputs[k].clone() for k in fresh}
    set_b = query_set_b(defn, wl, fresh, ARGS.seed)
    fn = load_candidate()
    flush = torch.empty(max(ARGS.flush_bytes // 4, 1), dtype=torch.float32, device=DEVICE)
    e0, e1 = _EVENT(enable_timing=True), _EVENT(enable_timing=True)
    samples = []
    with torch.no_grad():
        warm_sig = None
        for wi in range(3):  # warm-up (JIT already done by compile)
            res = fn(**inputs)
            if wi == 0:
                warm_sig = _bench_output_sig(res, defn)
        _SYNC()
        for s in range(ARGS.samples):
            src = set_a if s % 2 == 0 else set_b
            for k in fresh:
                inputs[k].copy_(src[k])
            flush.zero_()
            _SYNC()
            _RECORD(e0)
            res = fn(**inputs)
            _SYNC()
            _RECORD(e1)
            _EV_SYNC(e1)
            samples.append(float(_ELAPSED(e0, e1)) * 1000.0)
            if s == ARGS.samples - 1 and (s % 2 == 0) and warm_sig is not None:
                last_sig = _bench_output_sig(res, defn)
                if (last_sig != last_sig) or (warm_sig != warm_sig) or abs(last_sig - warm_sig) > 1e-2 * (1.0 + abs(warm_sig)):
                    die(f"bench output diverged from warmup: warmup={warm_sig:.6g} last={last_sig:.6g}")
    print(json.dumps({"samples_us": samples, "pre_call_flushes": len(samples)}))


def bytes_moved(defn, wl, inputs, outs):
    """Lower bound on DRAM traffic: gathered KV rows + small inputs + outputs."""
    total = 0
    idx = None
    for k, v in inputs.items():
        if torch.is_tensor(v) and v.dtype in (torch.int32, torch.int64) and v.dim() == 1 and "indices" in k:
            idx = v.numel()
    for k, v in inputs.items():
        if not torch.is_tensor(v):
            continue
        if v.numel() > FRESH_NUMEL_MAX and idx is not None and v.dim() >= 2:
            row = v[0].numel() * v.element_size()
            total += idx * row
        else:
            total += v.numel() * v.element_size()
    for t in outs:
        total += t.numel() * t.element_size()
    return total


def profile_case(defn, case, wl, fn, inputs):
    """Warm median and achieved bandwidth of one case, as one line of text."""
    with torch.no_grad():
        outs = as_tuple(fn(**inputs), defn)
        _SYNC()
        e0, e1 = _EVENT(enable_timing=True), _EVENT(enable_timing=True)
        times = []
        for _ in range(20):
            _RECORD(e0)
            fn(**inputs)
            _SYNC()
            _RECORD(e1)
            _EV_SYNC(e1)
            times.append(float(_ELAPSED(e0, e1)) * 1000.0)
    times.sort()
    med = times[len(times) // 2]
    nbytes = bytes_moved(defn, wl, inputs, outs)
    gbps = nbytes / (med * 1e-6) / 1e9 if med > 0 else 0.0
    return (f"case {case} axes={wl.get('axes')}: median {med:.1f}us warm, ~{nbytes/1e6:.2f}MB min traffic, "
            f"{gbps:.0f} GB/s ({100*gbps/ARGS.peak_gbps:.0f}% of {ARGS.peak_gbps:.0f} GB/s peak)")


def profile_kernels():
    """Triton metadata of every kernel in the current TRITON_CACHE_DIR."""
    parts = []
    root = os.environ.get("TRITON_CACHE_DIR", "")
    for meta in sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
        try:
            with open(meta) as f:
                m = json.load(f)
        except Exception:
            continue
        if not isinstance(m, dict) or "num_warps" not in m:
            continue
        parts.append(f"kernel {m.get('name', '?')}: warps={m.get('num_warps')} stages={m.get('num_stages')} "
                     f"lds={m.get('shared', 0)}B waves_per_eu={m.get('waves_per_eu', '-')}")
    return parts


def cmd_profile(defn):
    wl = load_workload(ARGS.case)
    inputs, _ = build_inputs(defn, wl, ARGS.seed)
    line = profile_case(defn, ARGS.case, wl, load_candidate(), inputs)
    print("; ".join([line] + profile_kernels()))


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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
    import contextlib
    import statistics
    import traceback

    real_stdout = sys.stdout
    input_cache = {}   # (case, seed) -> (inputs, fresh, big, sums_before, set_a, set_b)
    ref_cache = {}     # (case, seed) -> {"A": outs_a, "B": outs_b}
    fn_cache = {}      # (src_sha, cache_dir) -> fn; a new cache dir needs its own kernel binaries
    flush_buf = [None, 0]
    ref_fn = reference_fn(defn)
    names = list(defn["outputs"].keys())
    oracle_dir = os.path.join("/tmp", "karsi-resident-oracle")
    os.makedirs(oracle_dir, exist_ok=True)
    e0, e1 = _EVENT(enable_timing=True), _EVENT(enable_timing=True)

    def get_case_data(case, seed):
        key = (case, seed)
        if key not in input_cache:
            wl = load_workload(case)
            inputs, fresh = build_inputs(defn, wl, seed)
            big = [k for k, v in inputs.items() if torch.is_tensor(v) and k not in fresh]
            sums_before = {k: checksum(inputs[k]) for k in big}
            set_a = {k: inputs[k].clone() for k in fresh}
            set_b = query_set_b(defn, wl, fresh, seed)
            input_cache[key] = (inputs, fresh, big, sums_before, set_a, set_b)
        if key not in ref_cache:
            inputs, fresh, _, _, set_a, set_b = input_cache[key]
            with torch.no_grad():
                for k in fresh:
                    inputs[k].copy_(set_a[k])
                outs_a = [t.detach().cpu() for t in as_tuple(ref_fn(**inputs), defn)]
                for k in fresh:
                    inputs[k].copy_(set_b[k])
                outs_b = [t.detach().cpu() for t in as_tuple(ref_fn(**inputs), defn)]
                for k in fresh:
                    inputs[k].copy_(set_a[k])
            ref_cache[key] = {"A": outs_a, "B": outs_b}
        return input_cache[key], ref_cache[key]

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
        fn = get_fn(req, *open_source(req))
        lines = []
        for case in [int(c) for c in req.get("cases") or []]:
            (inputs, fresh, _, _, set_a, _), _ = get_case_data(case, base + case)
            for k in fresh:
                inputs[k].copy_(set_a[k])
            lines.append(profile_case(defn, case, load_workload(case), fn, inputs))
        if not lines:
            raise ValueError("profile needs a non-empty cases list")
        return "\n".join(lines + profile_kernels())

    def measure(req, cases):
        """Measure [(case, seed)]. Returns {case: result}."""
        src_sha, cache_dir = open_source(req)
        out = {case: measure_case(req, case, seed, src_sha, cache_dir) for case, seed in cases}
        # Sign after the last case: each case may compile more kernels, and a signature taken
        # in between would look like a changed binary in the next request.
        if any(r["correct"] for r in out.values()):
            with open(req["source_path"]) as f:
                sig = hashlib.sha256(artifact_doc(f.read(), kernel_binaries()).encode()).hexdigest()
            for r in out.values():
                if r["correct"]:
                    r["native_signature"] = sig
        return out

    def measure_case(req, case, seed, src_sha, cache_dir):
        samples = max(1, int(req.get("samples") or 4))
        flush_bytes = int(req.get("flush_bytes") or ARGS.flush_bytes)
        cold = (req.get("timing_mode") or "cold") == "cold"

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

        (inputs, fresh, big, sums_before, set_a, set_b), ref = get_case_data(case, seed)
        try:
            with torch.no_grad():
                for k in fresh:
                    inputs[k].copy_(set_a[k])
                outs_a = [t.clone() for t in as_tuple(fn(**inputs), defn)]
                _SYNC()
                for k in fresh:
                    inputs[k].copy_(set_b[k])
                outs_b = [t.clone() for t in as_tuple(fn(**inputs), defn)]
                _SYNC()
        except Exception:
            return {
                "source_sha256": src_sha,
                "correct": False,
                "compile_ok": False,
                "compile_stderr": traceback.format_exc()[-4000:],
                "error_stage": "compile",
                "cache_dir": cache_dir,
            }

        errors = []
        mutated = [k for k in big if checksum(inputs[k]) != sums_before[k]]
        if mutated:
            errors.append(f"candidate mutated read-only input(s): {mutated}")
            input_cache.pop((case, seed))  # rebuild: the next candidate must see clean inputs
        if len(outs_a) != len(names):
            errors.append(f"candidate returned {len(outs_a)} outputs, expected {len(names)}")
        else:
            for i, n in enumerate(names):
                for tag, outs in (("A", outs_a), ("B", outs_b)):
                    e = compare(f"{n}[query set {tag}]", outs[i], ref[tag][i])
                    if e:
                        errors.append(e)

        oracle_path = ""
        if len(outs_a) == len(names):
            e_s, g_s = sample_oracle_pair(ref["A"][0], outs_a[0])
            eb_s, gb_s = sample_oracle_pair(ref["B"][0], outs_b[0])
            oracle_path = os.path.join(oracle_dir, f"{src_sha[:16]}_c{case}_s{seed}.json")
            with open(oracle_path, "w") as f:
                json.dump({
                    "expected": e_s,
                    "output": g_s,
                    "expected_b": eb_s,
                    "output_b": gb_s,
                    "mutated_input": bool(mutated),
                    "config": ORACLE_CONFIG,
                }, f)

        if errors:
            return {
                "source_sha256": src_sha,
                "correct": False,
                "compile_ok": True,
                "check_stderr": " | ".join(errors)[:4000],
                "error_stage": "check",
                "cache_dir": cache_dir,
                "oracle_out_path": oracle_path,
            }

        need_elems = max(flush_bytes // 4, 1)
        if flush_buf[0] is None or flush_buf[1] != need_elems:
            flush_buf[0] = torch.empty(need_elems, dtype=torch.float32, device=DEVICE)
            flush_buf[1] = need_elems
        flush = flush_buf[0]
        times = []
        with torch.no_grad():
            for _ in range(2):
                fn(**inputs)
            _SYNC()
            for s in range(samples):
                src_set = set_a if s % 2 == 0 else set_b
                for k in fresh:
                    inputs[k].copy_(src_set[k])
                if cold:
                    flush.zero_()
                _SYNC()
                _RECORD(e0)
                fn(**inputs)
                _SYNC()
                _RECORD(e1)
                _EV_SYNC(e1)
                times.append(float(_ELAPSED(e0, e1)) * 1000.0)

        return {
            "source_sha256": src_sha,
            "correct": True,
            "compile_ok": True,
            "samples_us": times,
            "median_us": float(statistics.median(times)),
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
            resp = {"id": req_id, "ok": False, "error": traceback.format_exc()[-2000:]}
        real_stdout.write(json.dumps(resp) + "\n")
        real_stdout.flush()


def tensor_stats(name, t):
    """Shape, stride and value facts of one input; CSR-style pointers also get their row lengths."""
    out = {"name": name, "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""), "stride": list(t.stride()), "numel": t.numel()}
    if t.numel() == 0:
        return out
    if t.is_floating_point():
        f = t.float()
        out["valid_fraction"] = float((torch.isfinite(f) & (f != 0)).float().mean())
        out["valid_rule"] = "finite and nonzero"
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
    print(json.dumps({"cases": cases}))


def cmd_check_multi(defn):
    """Check multiple cases in one process (each using seed = ARGS.seed + case_id)."""
    cases = case_list()
    if not ARGS.ref_dir:
        die("--ref-dir is required for check-multi", 2)
    fn = load_candidate()
    names = list(defn["outputs"].keys())
    all_errors = []
    if ARGS.oracle_dir:
        os.makedirs(ARGS.oracle_dir, exist_ok=True)
    for case in cases:
        case_seed = ARGS.seed + case
        wl = load_workload(case)
        ref_path = os.path.join(ARGS.ref_dir, f"ref_case_{case}_{ARGS.mode}_seed_{case_seed}.bin")
        ref = _load_ref(ref_path)
        inputs, fresh = build_inputs(defn, wl, case_seed)
        big = [k for k, v in inputs.items() if torch.is_tensor(v) and k not in fresh]
        sums_before = {k: checksum(inputs[k]) for k in big}
        with torch.no_grad():
            outs_a = [t.clone() for t in as_tuple(fn(**inputs), defn)]
            _SYNC()
            for k, v in query_set_b(defn, wl, fresh, case_seed).items():
                inputs[k].copy_(v)
            outs_b = [t.clone() for t in as_tuple(fn(**inputs), defn)]
            _SYNC()
        mutated = [k for k in big if checksum(inputs[k]) != sums_before[k]]
        if mutated:
            all_errors.append(f"case {case}: mutated read-only input(s): {mutated}")
        if len(outs_a) != len(names):
            all_errors.append(f"case {case}: returned {len(outs_a)} outputs, expected {len(names)}")
        else:
            for i, n in enumerate(names):
                for tag, outs in (("A", outs_a), ("B", outs_b)):
                    e = compare(f"case {case} {n}[query set {tag}]", outs[i], ref[tag][i])
                    if e:
                        all_errors.append(e)
        if ARGS.oracle_dir and len(outs_a) == len(names):
            e_s, g_s = sample_oracle_pair(ref["A"][0], outs_a[0])
            eb_s, gb_s = sample_oracle_pair(ref["B"][0], outs_b[0])
            op = os.path.join(ARGS.oracle_dir, f"case_{case}_seed_{case_seed}.oracle.json")
            with open(op, "w") as f:
                json.dump({
                    "expected": e_s,
                    "output": g_s,
                    "expected_b": eb_s,
                    "output_b": gb_s,
                    "mutated_input": bool(mutated),
                    "config": ORACLE_CONFIG,
                }, f)
    if all_errors:
        die("check-multi failed: " + " | ".join(all_errors))


def cmd_bench_multi(defn):
    """Benchmark multiple cases inside ONE fresh isolated process (strict L2 flush + A/B alternation per case)."""
    cases = case_list()
    fn = load_candidate()
    flush = torch.empty(max(ARGS.flush_bytes // 4, 1), dtype=torch.float32, device=DEVICE)
    e0, e1 = _EVENT(enable_timing=True), _EVENT(enable_timing=True)
    out = {}
    for case in cases:
        case_seed = ARGS.seed + case
        wl = load_workload(case)
        inputs, fresh = build_inputs(defn, wl, case_seed)
        set_a = {k: inputs[k].clone() for k in fresh}
        set_b = query_set_b(defn, wl, fresh, case_seed)
        samples = []
        with torch.no_grad():
            for _ in range(3):
                fn(**inputs)
            _SYNC()
            for s in range(ARGS.samples):
                src = set_a if s % 2 == 0 else set_b
                for k in fresh:
                    inputs[k].copy_(src[k])
                flush.zero_()
                _SYNC()
                _RECORD(e0)
                fn(**inputs)
                _SYNC()
                _RECORD(e1)
                _EV_SYNC(e1)
                samples.append(float(_ELAPSED(e0, e1)) * 1000.0)
        out[str(case)] = {"samples_us": samples, "pre_call_flushes": len(samples)}
        del inputs, set_a, set_b
    print(json.dumps({"cases": out}))


def main():
    defn = load_definition()
    if not torch.cuda.is_available():
        die("no GPU visible to torch", 2)
    {
        "compile": cmd_compile,
        "reference": cmd_reference,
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
