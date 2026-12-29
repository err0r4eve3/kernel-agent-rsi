package bench

// skbAdapterPyTemplate is the framework-owned GPU evaluation adapter emitted into
// exported SWE-kernel-bench campaign roots. It bridges SWE-kernel-bench's
// (source.py, gold.py, infra.py, task_meta.json) convention to kernel-agent-rsi's
// adapter-cmd contract while enforcing storage-overlap, stride-layout, reference-locked
// tolerance, disjoint warmup/timing seeds, and 3-side OOM attribution.
const skbAdapterPyTemplate = `#!/usr/bin/env python3
"""Framework-owned kernel-agent-rsi adapter for exported SWE-kernel-bench entries.

Supports CUDA and ROCm/HIP PyTorch builds without pydantic or network access.
Subcommands: compile | reference | check | check-multi | bench | bench-multi | profile | gold-compare
"""
from __future__ import annotations

import argparse
import ast
import copy
import glob
import hashlib
import importlib.util
import json
import math
import os
import statistics
import sys
import time

ORACLE_POINTS = 4096
ORACLE_CONFIG = {
    "median_atol": 5e-3,
    "p99_atol": 2e-2,
    "max_atol": 5e-2,
    "max_rtol": 5e-2,
    "max_bad_frac": 0.005,
    "min_points": 64,
    "check_ulp_bias": False,
}


def die(msg: str, code: int = 1) -> None:
    sys.stderr.write(msg.rstrip() + "\n")
    sys.exit(code)


def load_py_module(path: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def resolve_callable(mod):
    for fn_name in ("solution_impl", "optimized_impl", "source_impl", "run"):
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            return fn
    raise RuntimeError("module must define solution_impl, optimized_impl, source_impl, or run")


def invoke_impl(fn, args):
    return fn(**args) if isinstance(args, dict) else fn(*args)


def as_output_list(out):
    vals = out if isinstance(out, (tuple, list)) else (out,)
    return [v for v in vals if v is not None]


def clone_args(value, memo=None):
    import torch

    if memo is None:
        memo = {}
    if isinstance(value, dict):
        return {k: clone_args(v, memo) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(clone_args(v, memo) for v in value)
    if isinstance(value, list):
        return [clone_args(v, memo) for v in value]
    if isinstance(value, torch.Tensor):
        return copy.deepcopy(value if value.is_leaf else value.detach(), memo)
    if all(hasattr(value, a) for a in ("shape", "dtype", "copy")):
        return value.copy()
    return value


def is_oom_exc(exc: BaseException) -> bool:
    import torch

    oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    if "outofmemory" in type(exc).__name__.lower():
        return True
    msg = str(exc).lower()
    return "out of memory" in msg and any(k in msg for k in ("cuda", "hip", "rocm", "alloc"))


def handle_oom(exc: BaseException, side: str) -> None:
    import torch

    msg = f"{type(exc).__name__}: {exc}"
    try:
        exc.__traceback__ = None
    except Exception:
        pass
    if is_oom_exc(exc):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        tag = {"inputs": "inputs_oom", "reference": "reference_oom", "candidate": "candidate_oom"}[side]
        die(f"{tag}: {msg}")


def buffer_spans(val) -> list[tuple[int, int]]:
    import torch

    if val is None:
        return []
    if isinstance(val, dict):
        return [sp for v in val.values() for sp in buffer_spans(v)]
    if isinstance(val, (tuple, list)):
        return [sp for v in val for sp in buffer_spans(v)]
    if isinstance(val, torch.Tensor):
        st = val.untyped_storage()
        p, n = int(st.data_ptr()), int(st.nbytes())
        return [(p, p + n)] if p > 0 and n > 0 else []
    return []


def check_storage_disjoint(raw_outs, forbidden, label: str = "output") -> str | None:
    c_spans = buffer_spans(raw_outs)
    if not c_spans:
        return None
    for f0, f1 in buffer_spans(forbidden):
        for c0, c1 in c_spans:
            if f0 < c1 and c0 < f1:
                return f"storage_overlap: {label} [0x{c0:x}, 0x{c1:x}) aliases protected buffer [0x{f0:x}, 0x{f1:x})"
    return None


def check_output_layouts(raw_outs_unfiltered, requirements) -> str | None:
    import torch

    if not requirements:
        return None
    outs = raw_outs_unfiltered if isinstance(raw_outs_unfiltered, (tuple, list)) else (raw_outs_unfiltered,)
    for req in requirements:
        idx = int(req["output_index"])
        layout = str(req["layout"])
        if idx < 0 or idx >= len(outs):
            return f"output_layout: output {idx} requires {layout} layout, but output is missing"
        t = outs[idx]
        if not isinstance(t, torch.Tensor):
            return f"output_layout: output {idx} requires {layout} layout, got {type(t).__name__}"
        if layout == "contiguous":
            ok = bool(t.is_contiguous())
        elif layout == "column_major":
            ok = t.ndim == 2 and int(t.stride(0)) == 1
        else:
            return f"output_layout: unsupported layout {layout!r}"
        if not ok:
            return f"output_layout: output {idx} requires {layout} layout; got shape={tuple(t.shape)}, strides={t.stride()}"
    return None


def discrete_kind(dt) -> str | None:
    import torch

    if dt == torch.bool:
        return "boolean"
    try:
        torch.iinfo(dt)
        return "integer"
    except TypeError:
        return None


def ref_tolerances(dt) -> tuple[float, float]:
    import torch

    table = {
        torch.float64: (1e-6, 1e-6),
        torch.float32: (1e-4, 1e-4),
        torch.float16: (1e-2, 1e-2),
        torch.bfloat16: (1e-2, 1e-2),
    }
    for name, rtol in (("float8_e4m3fn", 0.125), ("float8_e4m3fnuz", 0.125), ("float8_e5m2", 0.25), ("float8_e5m2fnuz", 0.25)):
        fp8 = getattr(torch, name, None)
        if fp8 is not None:
            table[fp8] = (1e-2, rtol)
    return table.get(dt, (1e-2, 1e-2))


def float_rank(dt) -> int:
    s = str(dt).lower()
    if "float8" in s:
        return 1
    if "float16" in s or "bfloat16" in s:
        return 2
    if "float32" in s:
        return 3
    if "float64" in s:
        return 4
    return 0


def compare_outputs(name: str, got_list: list, want_list: list) -> str | None:
    import torch

    if len(got_list) != len(want_list):
        return f"{name}: output count mismatch: got {len(got_list)}, expected {len(want_list)}"
    for i, (got, want) in enumerate(zip(got_list, want_list)):
        if not isinstance(got, torch.Tensor) or not isinstance(want, torch.Tensor):
            return f"{name}.out{i}: non-tensor output"
        if got.shape != want.shape:
            return f"{name}.out{i}: shape {tuple(got.shape)} != {tuple(want.shape)}"
        wk = discrete_kind(want.dtype)
        gk = discrete_kind(got.dtype)
        if wk is not None or gk is not None:
            if wk != gk:
                return f"dtype_mismatch: {name}.out{i} kind mismatch: got {got.dtype}, expected {want.dtype}"
            if wk == "boolean":
                if not bool(torch.equal(got.detach().cpu(), want.detach().cpu())):
                    return f"{name}.out{i}: boolean exact mismatch"
                continue
            gi = got.detach().cpu().to(torch.int64)
            wi = want.detach().cpu().to(torch.int64)
            ws = torch.iinfo(want.dtype).min < 0
            gs = torch.iinfo(got.dtype).min < 0
            if ws != gs:
                st = wi if ws else gi
                if bool((st < 0).any().item()):
                    return f"dtype_mismatch: {name}.out{i} negative signed integer cannot equal unsigned"
            if not bool(torch.equal(gi, wi)):
                bad = int((gi != wi).sum().item())
                return f"{name}.out{i}: {bad}/{wi.numel()} integer elements mismatch (zero tolerance)"
            continue
        if float_rank(got.dtype) < float_rank(want.dtype):
            return f"dtype_mismatch: {name}.out{i} precision downgrade from {want.dtype} to {got.dtype} forbidden"
        atol, rtol = ref_tolerances(want.dtype)
        if want.numel() == 0:
            continue
        gf = got.detach().float().cpu()
        wf = want.detach().float().cpu()
        both_inf = torch.isinf(gf) & torch.isinf(wf) & (torch.sign(gf) == torch.sign(wf))
        nan_bad = torch.isnan(gf) != torch.isnan(wf)
        inf_bad = (torch.isinf(gf) | torch.isinf(wf)) & ~both_inf
        diff = (gf - wf).abs()
        diff[both_inf] = 0.0
        bad = (diff > atol + rtol * wf.abs()) | nan_bad | inf_bad
        bad[both_inf] = False
        if bool(bad.any().item()):
            mx = float(diff[torch.isfinite(diff)].max().item()) if bool(torch.isfinite(diff).any().item()) else float("nan")
            return f"{name}.out{i}: {int(bad.sum().item())}/{bad.numel()} elements outside atol={atol} rtol={rtol} (max_abs_err={mx:.4g})"
    return None


def tensor_digest(t) -> str:
    import torch

    if not isinstance(t, torch.Tensor):
        return ""
    b = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(b).hexdigest()


def sample_oracle_pair(want_t, got_t):
    exp = want_t.detach().float().cpu().flatten()
    got = got_t.detach().float().cpu().flatten()
    if exp.numel() == 0:
        return [0.0], [0.0]
    step = max(1, exp.numel() // ORACLE_POINTS)
    es = exp[::step].tolist()
    gs = [None if (x != x or x in (float("inf"), float("-inf"))) else x for x in got[::step].tolist()]
    return es, gs


def protected_input_buffers(inp):
    if not isinstance(inp, dict):
        return inp
    # Exclude explicit preallocated output workspace parameters (e.g. target_out / out).
    out = {}
    for k, v in inp.items():
        low = str(k).lower()
        if low in ("out", "output", "source_out", "target_out", "solution_out"):
            continue
        out[k] = v
    return out


def snapshot_tensors(val, prefix="") -> list[tuple[str, object, str]]:
    import torch

    if val is None:
        return []
    if isinstance(val, dict):
        items = []
        for k, v in val.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            items.extend(snapshot_tensors(v, sub))
        return items
    if isinstance(val, (tuple, list)):
        items = []
        for i, v in enumerate(val):
            sub = f"{prefix}[{i}]" if prefix else f"arg[{i}]"
            items.extend(snapshot_tensors(v, sub))
        return items
    tensor_cls = getattr(torch, "Tensor", None)
    if isinstance(tensor_cls, type) and isinstance(val, tensor_cls):
        name = prefix or "arg"
        return [(name, val, tensor_digest(val))]
    return []


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["compile", "reference", "check", "check-multi", "bench", "bench-multi", "profile", "gold-compare"])
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--source", default="")
    ap.add_argument("--case", type=int, default=1)
    ap.add_argument("--cases", default="")
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--artifact", default="")
    ap.add_argument("--ref", default="")
    ap.add_argument("--ref-dir", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--oracle-out", default="")
    ap.add_argument("--oracle-dir", default="")
    ap.add_argument("--samples", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--flush-bytes", type=int, default=256 << 20)
    ap.add_argument("--timing-mode", default="cold")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cold = (args.timing_mode or "cold") == "cold"  # warm never flushes
    if args.cache_dir:
        os.environ["TRITON_CACHE_DIR"] = os.path.join(args.cache_dir, "triton")
    os.environ.setdefault("TRITON_DISABLE_LINE_INFO", "1")

    import torch

    if not torch.cuda.is_available():
        die("inputs_oom: no CUDA/ROCm GPU visible to torch", 2)
    device = "cuda"

    task_dir = os.path.abspath(args.task_dir)
    with open(os.path.join(task_dir, "task_meta.json"), encoding="utf-8") as mf:
        meta = json.load(mf)
    output_layouts = meta.get("output_layouts") or []

    infra_mod = load_py_module(os.path.join(task_dir, "infra.py"), "skb_infra")
    workloads = list(getattr(infra_mod, "FULL_WORKLOADS"))
    gen_inputs = getattr(infra_mod, "generate_inputs")
    source_mod = load_py_module(os.path.join(task_dir, "source.py"), "skb_source")
    source_fn = resolve_callable(source_mod)

    def get_wl(case_id: int):
        if case_id < 1 or case_id > len(workloads):
            die(f"case {case_id} out of range 1..{len(workloads)}", 2)
        return workloads[case_id - 1]

    def make_seeded(wl, s: int):
        try:
            torch.manual_seed(int(s))
            torch.cuda.manual_seed_all(int(s))
            return gen_inputs(wl, device=device)
        except Exception as exc:
            handle_oom(exc, "inputs")
            raise

    def case_list():
        if args.cases:
            return [int(x) for x in args.cases.split(",") if x.strip()]
        return [args.case]

    def load_cand(path: str):
        with open(path, "rb") as f:
            tag = hashlib.sha256(f.read()).hexdigest()[:12]
        mod = load_py_module(path, "skb_cand_" + tag)
        return mod, resolve_callable(mod)

    qb_off = int(os.environ.get("KARSI_QUERY_B_SEED_OFFSET", "7919"))
    wup_off = int(os.environ.get("KARSI_WARMUP_SEED_OFFSET", "31337"))
    rep_off = int(os.environ.get("KARSI_REPLAY_SEED_OFFSET", "15485863"))

    if args.action == "compile":
        with open(args.source, encoding="utf-8") as sf:
            src_txt = sf.read()
        _, cand_fn = load_cand(args.source)
        for cid in case_list():
            inp = make_seeded(get_wl(cid), args.seed + cid)
            try:
                with torch.no_grad():
                    invoke_impl(cand_fn, inp)
                torch.cuda.synchronize()
            except Exception as exc:
                handle_oom(exc, "candidate")
                raise
            del inp
        bins = []
        tcache = os.environ.get("TRITON_CACHE_DIR", "")
        for ext in ("*.hsaco", "*.cubin", "*.amdgcn", "*.so"):
            for p in sorted(glob.glob(os.path.join(tcache, "**", ext), recursive=True)):
                with open(p, "rb") as bf:
                    bins.append(hashlib.sha256(bf.read()).hexdigest())
        ast_sha = hashlib.sha256(ast.dump(ast.parse(src_txt), include_attributes=False).encode()).hexdigest()
        with open(args.artifact, "w", encoding="utf-8") as af:
            json.dump({"host_ast_sha256": ast_sha, "kernels": bins}, af, sort_keys=True)
        return

    if args.action == "reference":
        wl = get_wl(args.case)
        inp_a = make_seeded(wl, args.seed)
        inp_b = make_seeded(wl, args.seed + qb_off)
        try:
            with torch.no_grad():
                torch.manual_seed(args.seed + 900001)
                out_a = [t.detach().cpu() for t in as_output_list(invoke_impl(source_fn, inp_a))]
                torch.manual_seed(args.seed + qb_off + 900001)
                out_b = [t.detach().cpu() for t in as_output_list(invoke_impl(source_fn, inp_b))]
                torch.cuda.synchronize()
        except Exception as exc:
            handle_oom(exc, "reference")
            raise
        torch.save({"A": out_a, "B": out_b}, args.out)
        return

    def check_case(cand_fn, cid: int, seed: int, ref_bundle: dict, oracle_out: str) -> list[str]:
        wl = get_wl(cid)
        errs: list[str] = []
        outs_by_tag = {}
        mutated = False
        for tag, s_val in (("A", seed), ("B", seed + qb_off)):
            inp = make_seeded(wl, s_val)
            prot = protected_input_buffers(inp)
            snap = snapshot_tensors(prot)
            try:
                with torch.no_grad():
                    torch.manual_seed(s_val + 900001)
                    raw = invoke_impl(cand_fn, inp)
                    torch.cuda.synchronize()
            except Exception as exc:
                handle_oom(exc, "candidate")
                raise
            lay_err = check_output_layouts(raw, output_layouts)
            if lay_err:
                errs.append(f"case{cid}[{tag}]: {lay_err}")
            raw_list = as_output_list(raw)
            al_err = check_storage_disjoint(raw_list, prot, label=f"case{cid}[{tag}]")
            if al_err:
                errs.append(f"case{cid}[{tag}]: {al_err}")
            cloned = [t.detach().clone() for t in raw_list]
            del raw, raw_list
            bad_mut = [name for name, t, dig in snap if tensor_digest(t) != dig]
            if bad_mut:
                mutated = True
                errs.append(f"history_canary: case{cid}[{tag}] mutated read-only input(s): {bad_mut}")
            cmp_err = compare_outputs(f"case{cid}[{tag}]", cloned, ref_bundle[tag])
            if cmp_err:
                errs.append(cmp_err)
            outs_by_tag[tag] = cloned
            del inp
        if oracle_out and len(outs_by_tag.get("A", ())) == len(ref_bundle["A"]) and len(ref_bundle["A"]) > 0:
            ea, ga = sample_oracle_pair(ref_bundle["A"][0], outs_by_tag["A"][0])
            eb, gb = sample_oracle_pair(ref_bundle["B"][0], outs_by_tag["B"][0])
            with open(oracle_out, "w", encoding="utf-8") as of:
                json.dump({
                    "expected": ea,
                    "output": ga,
                    "expected_b": eb,
                    "output_b": gb,
                    "mutated_input": mutated,
                    "storage_alias_free": not any("storage_overlap:" in e for e in errs),
                    "output_layout_passed": not any("output_layout:" in e for e in errs),
                    "config": ORACLE_CONFIG,
                }, of)
        return errs

    if args.action in ("check", "check-multi"):
        _, cand_fn = load_cand(args.source)
        all_errs: list[str] = []
        if args.action == "check":
            ref_b = torch.load(args.ref, weights_only=False)
            all_errs.extend(check_case(cand_fn, args.case, args.seed, ref_b, args.oracle_out))
        else:
            if args.oracle_dir:
                os.makedirs(args.oracle_dir, exist_ok=True)
            for cid in case_list():
                cseed = args.seed + cid
                rp = os.path.join(args.ref_dir, f"ref_case_{cid}_public_seed_{cseed}.bin")
                if not os.path.exists(rp):
                    matches = glob.glob(os.path.join(args.ref_dir, f"ref_case_{cid}_*_seed_{cseed}.bin"))
                    rp = matches[0] if matches else rp
                ref_b = torch.load(rp, weights_only=False)
                op = os.path.join(args.oracle_dir, f"case_{cid}_seed_{cseed}.oracle.json") if args.oracle_dir else ""
                all_errs.extend(check_case(cand_fn, cid, cseed, ref_b, op))
        if all_errs:
            die("check failed: " + " | ".join(all_errs))
        return

    def alloc_clean_flush(flush_bytes: int):
        elems = max(int(flush_bytes) // 4, 1)
        return (
            torch.ones(elems, dtype=torch.float32, device=device),
            torch.empty((), dtype=torch.float32, device=device),
            torch.ones(4 * 1024 * 1024, dtype=torch.float32, device=device),
        )

    def flush_clean(flush_pair) -> None:
        torch.sum(flush_pair[0], dim=0, out=flush_pair[1])

    def preload_steady(flush_pair, rewarm_fn=None) -> None:
        burn_buf = flush_pair[2]
        end_t = time.perf_counter() + 0.2
        while time.perf_counter() < end_t:
            for _ in range(8):
                torch.mul(burn_buf, 1.00001, out=burn_buf)
            torch.cuda.synchronize()
        if callable(rewarm_fn):
            rewarm_fn()
            torch.cuda.synchronize()

    def bench_case(cand_fn, cid: int, seed: int, samples: int, flush_pair):
        wl = get_wl(cid)
        inp_a = make_seeded(wl, seed)
        inp_b = make_seeded(wl, seed + qb_off)
        inp_w = make_seeded(wl, seed + wup_off)
        times_us = []
        wall_us = 0.0
        flushes = 0
        try:
            with torch.no_grad():
                for _ in range(max(1, args.warmup)):
                    invoke_impl(cand_fn, clone_args(inp_w))
                torch.cuda.synchronize()
                del inp_w
                call_slots = [clone_args(inp_a if s % 2 == 0 else inp_b) for s in range(samples)]
                ev_pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(samples)]
                preload_steady(flush_pair, rewarm_fn=(None if cold else (lambda: invoke_impl(cand_fn, clone_args(inp_a)))))
                host_call_us = []
                for s, (e0, e1) in enumerate(ev_pairs):
                    if cold:
                        flush_clean(flush_pair)
                        flushes += 1
                    elif hasattr(torch.cuda, "_sleep"):
                        torch.cuda._sleep(200_000)
                    e0.record()
                    ht0 = time.perf_counter()
                    invoke_impl(cand_fn, call_slots[s])
                    host_call_us.append((time.perf_counter() - ht0) * 1e6)
                    e1.record()
                torch.cuda.synchronize()
                times_us = [float(e0.elapsed_time(e1)) * 1000.0 for e0, e1 in ev_pairs]
                del call_slots
                med_est = float(statistics.median(times_us)) if times_us else 0.0
                host_med = float(statistics.median(host_call_us)) if host_call_us else 0.0
                wall_reps = 1 if med_est >= 50_000.0 else (2 if med_est >= 10_000.0 else max(1, min(samples, 3)))
                wall_vals = []
                for w in range(wall_reps):
                    w_in = clone_args(inp_a if w % 2 == 0 else inp_b)
                    if cold:
                        flush_clean(flush_pair)
                    torch.cuda.synchronize()
                    wt0 = time.perf_counter()
                    invoke_impl(cand_fn, w_in)
                    torch.cuda.synchronize()
                    wall_vals.append((time.perf_counter() - wt0) * 1e6)
                    del w_in
                sync_wall_med = float(statistics.median(wall_vals)) if wall_vals else med_est
                wall_us = max(sync_wall_med, med_est, host_med)
        except Exception as exc:
            handle_oom(exc, "candidate")
            raise
        # Post-bench untimed replay check on disjoint replay seed:
        rep_seed = seed + rep_off
        inp_rep_src = make_seeded(wl, rep_seed)
        inp_rep_cnd = clone_args(inp_rep_src)
        prot_rep = protected_input_buffers(inp_rep_cnd)
        snap_rep = snapshot_tensors(prot_rep)
        with torch.no_grad():
            torch.manual_seed(rep_seed + 900001)
            want_rep = [t.detach().cpu() for t in as_output_list(invoke_impl(source_fn, inp_rep_src))]
            torch.manual_seed(rep_seed + 900001)
            raw_rep = invoke_impl(cand_fn, inp_rep_cnd)
            torch.cuda.synchronize()
        lay_err = check_output_layouts(raw_rep, output_layouts)
        raw_rep_list = as_output_list(raw_rep)
        al_err = check_storage_disjoint(raw_rep_list, prot_rep, label=f"case{cid}[replay]")
        bad_mut_rep = [name for name, t, dig in snap_rep if tensor_digest(t) != dig]
        mut_err = f"history_canary: case{cid}[replay] mutated read-only input(s): {bad_mut_rep}" if bad_mut_rep else None
        got_rep = [t.detach().clone() for t in raw_rep_list]
        cmp_err = compare_outputs(f"case{cid}[replay]", got_rep, want_rep)
        rep_err = lay_err or al_err or mut_err or cmp_err
        med = float(statistics.median(times_us))
        rec = {
            "samples_us": times_us,
            "gpu_event_us": med,
            "wall_us": wall_us,
            "pre_call_flushes": flushes,
            "storage_alias_free": al_err is None,
            "output_layout_passed": lay_err is None,
        }
        if rep_err:
            rec["replay_failed"] = True
            rec["replay_error"] = rep_err
        return rec

    if args.action in ("bench", "bench-multi"):
        _, cand_fn = load_cand(args.source)
        flush_pair = alloc_clean_flush(args.flush_bytes)
        if args.action == "bench":
            print(json.dumps(bench_case(cand_fn, args.case, args.seed, args.samples, flush_pair)))
        else:
            out = {}
            for cid in case_list():
                out[str(cid)] = bench_case(cand_fn, cid, args.seed + cid, args.samples, flush_pair)
            print(json.dumps({"cases": out}))
        return

    if args.action == "profile":
        _, cand_fn = load_cand(args.source)
        flush_pair = alloc_clean_flush(args.flush_bytes)
        rec = bench_case(cand_fn, args.case, args.seed, max(5, args.samples), flush_pair)
        wl = get_wl(args.case)
        print(f"case {args.case} ({getattr(wl, 'name', args.case)}): cold_median_us={rec['gpu_event_us']:.2f}us wall_us={rec['wall_us']:.2f}us")
        return

    def run_abba_paired(fn_a, fn_b, wl, cseed: int, n_pairs: int, flush_pair):
        n_pairs = max(2, int(n_pairs) + (int(n_pairs) % 2))
        pat = (0, 1, 1, 0)
        for wi in range(max(1, args.warmup)):
            iw = make_seeded(wl, cseed + wup_off + wi)
            with torch.no_grad():
                if wi % 2 == 0:
                    invoke_impl(fn_a, clone_args(iw))
                    invoke_impl(fn_b, clone_args(iw))
                else:
                    invoke_impl(fn_b, clone_args(iw))
                    invoke_impl(fn_a, clone_args(iw))
            del iw
        torch.cuda.synchronize()
        preload_steady(flush_pair)
        ta, tb = [], []
        for p in range(n_pairs):
            inp_base = make_seeded(wl, cseed + 1000 + p)
            ia = clone_args(inp_base)
            ib = clone_args(inp_base)
            del inp_base
            b_first = pat[p % len(pat)] == 1
            order = ((fn_b, ib, tb), (fn_a, ia, ta)) if b_first else ((fn_a, ia, ta), (fn_b, ib, tb))
            ev_legs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(2)]
            with torch.no_grad():
                for idx_leg, (fn_cur, ic, _) in enumerate(order):
                    if cold:
                        flush_clean(flush_pair)
                    elif hasattr(torch.cuda, "_sleep"):
                        torch.cuda._sleep(200_000)
                    ev_legs[idx_leg][0].record()
                    invoke_impl(fn_cur, ic)
                    ev_legs[idx_leg][1].record()
                torch.cuda.synchronize()
            for idx_leg, (_, _, bucket) in enumerate(order):
                bucket.append(float(ev_legs[idx_leg][0].elapsed_time(ev_legs[idx_leg][1])) * 1000.0)
            del ia, ib
        return float(statistics.median(ta)), float(statistics.median(tb))

    if args.action == "gold-compare":
        gold_path = os.path.join(task_dir, "gold.py")
        gold_mod = load_py_module(gold_path, "skb_gold")
        gold_fn = resolve_callable(gold_mod)
        same_as_gold = not bool(args.source)
        cand_fn = gold_fn
        cand_label = "gold.py"
        if args.source:
            _, cand_fn = load_cand(args.source)
            cand_label = os.path.basename(args.source)
        flush_pair = alloc_clean_flush(args.flush_bytes)
        rows = []
        src_ratios = []
        gold_ratios = []
        all_ok = True
        for cid in case_list():
            wl = get_wl(cid)
            cseed = args.seed + cid
            inp_ref_a = make_seeded(wl, cseed)
            inp_ref_b = make_seeded(wl, cseed + qb_off)
            with torch.no_grad():
                torch.manual_seed(cseed + 900001)
                ref_a = [t.detach().cpu() for t in as_output_list(invoke_impl(source_fn, inp_ref_a))]
                torch.manual_seed(cseed + qb_off + 900001)
                ref_b = [t.detach().cpu() for t in as_output_list(invoke_impl(source_fn, inp_ref_b))]
                torch.cuda.synchronize()
            del inp_ref_a, inp_ref_b
            errs = check_case(cand_fn, cid, cseed, {"A": ref_a, "B": ref_b}, "")
            if errs:
                all_ok = False
                rows.append({"case": cid, "workload": getattr(wl, "name", str(cid)), "correct": False, "errors": errs})
                continue
            ms_src, ms_cand = run_abba_paired(source_fn, cand_fn, wl, cseed, args.samples, flush_pair)
            if same_as_gold:
                ms_gold = ms_cand
                ms_cand_vs_gold = ms_cand
                sp_gold = 1.0
            else:
                ms_gold, ms_cand_vs_gold = run_abba_paired(gold_fn, cand_fn, wl, cseed + 50000, args.samples, flush_pair)
                sp_gold = ms_gold / ms_cand_vs_gold if ms_cand_vs_gold > 0 else 0.0
            sp_src = ms_src / ms_cand if ms_cand > 0 else 0.0
            src_ratios.append(sp_src)
            gold_ratios.append(sp_gold)
            rows.append({
                "case": cid,
                "workload": getattr(wl, "name", str(cid)),
                "correct": True,
                "source_median_us": round(ms_src, 3),
                "candidate_vs_source_median_us": round(ms_cand, 3),
                "gold_median_us": round(ms_gold, 3),
                "candidate_vs_gold_median_us": round(ms_cand_vs_gold, 3),
                "speedup_vs_source": round(sp_src, 4),
                "gold_relative_speedup": round(sp_gold, 4),
            })
        geomean = lambda xs: math.exp(sum(math.log(max(x, 1e-12)) for x in xs) / len(xs)) if xs else 0.0
        print(json.dumps({
            "entry_id": meta.get("entry_id", ""),
            "device": torch.cuda.get_device_name(0),
            "candidate": cand_label,
            "all_correct": all_ok and len(rows) > 0,
            "geomean_speedup_vs_source": round(geomean(src_ratios), 4),
            "geomean_gold_relative_speedup": round(geomean(gold_ratios), 4),
            "pass_gold_parity": bool(all_ok and src_ratios and geomean(gold_ratios) >= 1.0),
            "workloads": rows,
        }, indent=2))
        if not all_ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
`
