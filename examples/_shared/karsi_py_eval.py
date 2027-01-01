"""Shared framework-owned anti-cheat, seed-derivation, layout/dtype contract,
native artifact signature, and 3-side OOM attribution primitives for Python
evaluation adapters (examples/flashinfer_trace_adapter & examples/atrex_triton_adapter).

Pure Python stdlib at import time (PyTorch is imported lazily when available)
so CI can run deterministic anti-cheat contract unit tests without a GPU.
"""
import ast
import glob
import hashlib
import json
import os

DEFAULT_QUERY_B_SEED_OFFSET = 7919
DEFAULT_CONFIRM_SEED_OFFSET = 1000003
DEFAULT_REPLAY_SEED_OFFSET = 15485863
DEFAULT_WARMUP_SEED_OFFSET = 31337

_SPARSE_ATTRS = {
    "coo": ("data", "row", "col"),
    "csr": ("data", "indices", "indptr"),
    "csc": ("data", "indices", "indptr"),
    "bsr": ("data", "indices", "indptr"),
    "dia": ("data", "offsets"),
}

_FLOAT_PRECISION_RANK = {
    "float8_e5m2": 1,
    "float8_e4m3fn": 2,
    "float8_e4m3fnuz": 2,
    "bfloat16": 3,
    "float16": 3,
    "half": 3,
    "float32": 4,
    "float": 4,
    "float64": 5,
    "double": 5,
}


def _try_import_torch():
    try:
        import torch

        return torch
    except Exception:
        return None


def query_b_seed_offset() -> int:
    return int(os.environ.get("KARSI_QUERY_B_SEED_OFFSET", str(DEFAULT_QUERY_B_SEED_OFFSET)))


def confirm_seed_offset() -> int:
    return int(os.environ.get("KARSI_CONFIRM_SEED_OFFSET", str(DEFAULT_CONFIRM_SEED_OFFSET)))


def replay_seed_offset() -> int:
    return int(os.environ.get("KARSI_REPLAY_SEED_OFFSET", str(DEFAULT_REPLAY_SEED_OFFSET)))


def warmup_seed_offset() -> int:
    return int(os.environ.get("KARSI_WARMUP_SEED_OFFSET", str(DEFAULT_WARMUP_SEED_OFFSET)))


def derive_case_seeds(base_seed: int, case_id: int) -> dict:
    """Return disjoint per-slot seeds for one (base_seed, case_id) evaluation."""
    qb = query_b_seed_offset()
    rep = replay_seed_offset()
    wup = warmup_seed_offset()
    s_a = int(base_seed) + int(case_id)
    return {
        "A": s_a,
        "B": s_a + qb,
        "corner": s_a + 2 * qb + 17,
        "warmup": s_a + wup,
        "replay": s_a + rep,
    }


def fast_native_signature(cache_dir: str, fallback_sha: str, file_hash_cache: dict | None = None) -> str:
    """Compute live native kernel signature from (.hsaco, .cubin, .amdgcn) in cache_dir,
    caching per-file SHA256 strictly by (path, mtime_ns, size).
    """
    if not cache_dir or not os.path.isdir(cache_dir):
        return fallback_sha
    files = []
    for ext in ("*.hsaco", "*.cubin", "*.amdgcn"):
        files.extend(glob.glob(os.path.join(cache_dir, "**", ext), recursive=True))
    if not files:
        return fallback_sha
    hashes = []
    for p in sorted(files):
        try:
            st = os.stat(p)
        except OSError:
            continue
        fkey = (p, st.st_mtime_ns, st.st_size)
        digest = file_hash_cache.get(fkey) if file_hash_cache is not None else None
        if digest is None:
            digest = sha256_file(p)
            if file_hash_cache is not None:
                file_hash_cache[fkey] = digest
        hashes.append(digest)
    if not hashes:
        return fallback_sha
    sig_doc = json.dumps({"kernels": sorted(hashes)}, sort_keys=True)
    return hashlib.sha256(sig_doc.encode()).hexdigest()


def buffer_storage_spans(value) -> list:
    """Return ``[(start_addr, end_addr), ...]`` underlying backing buffer ranges for ``value``.

    Checks ``untyped_storage()`` on PyTorch/duck-typed tensors (catching non-zero offset views),
    root ``.base`` for NumPy/CuPy arrays via ``__cuda_array_interface__`` / ``__array_interface__``,
    and CSR/COO sparse component arrays.
    """
    if value is None:
        return []
    if isinstance(value, dict):
        spans = []
        for item in value.values():
            spans.extend(buffer_storage_spans(item))
        return spans
    if isinstance(value, (tuple, list)):
        spans = []
        for item in value:
            spans.extend(buffer_storage_spans(item))
        return spans
    fmt = getattr(value, "format", None)
    if isinstance(fmt, str) and fmt in _SPARSE_ATTRS:
        names = _SPARSE_ATTRS[fmt]
        if all(hasattr(value, n) for n in names):
            return buffer_storage_spans(tuple(getattr(value, n) for n in names))
    try:
        if hasattr(value, "untyped_storage") and callable(value.untyped_storage):
            st = value.untyped_storage()
            start, size = int(st.data_ptr()), int(st.nbytes())
            return [(start, start + size)] if size > 0 and start > 0 else []
        cur = value
        while getattr(cur, "base", None) is not None and hasattr(cur.base, "nbytes"):
            cur = cur.base
        iface = getattr(cur, "__cuda_array_interface__", None)
        if iface is None and getattr(cur, "shape", None) != ():
            iface = getattr(cur, "__array_interface__", None)
        if isinstance(iface, dict) and "data" in iface and hasattr(cur, "nbytes"):
            start, size = int(iface["data"][0]), int(cur.nbytes)
            return [(start, start + size)] if size > 0 and start > 0 else []
    except Exception:
        return []
    return []


def detect_overlapping_output_indices(raw_outs, readonly_inputs) -> set[int]:
    """Return output tuple indices whose backing storage overlaps any read-only input buffer."""
    in_items = readonly_inputs.values() if isinstance(readonly_inputs, dict) else readonly_inputs
    in_spans = buffer_storage_spans(list(in_items))
    if not in_spans:
        return set()
    outs = raw_outs if isinstance(raw_outs, (tuple, list)) else (raw_outs,)
    overlapped = set()
    for idx, t in enumerate(outs):
        for c0, c1 in buffer_storage_spans(t):
            if any(f0 < c1 and c0 < f1 for f0, f1 in in_spans):
                overlapped.add(idx)
                break
    return overlapped


def check_storage_disjoint(candidate_out, forbidden_buffers, label: str = "output"):
    """Verify no buffer behind ``candidate_out`` overlaps any storage span in ``forbidden_buffers``."""
    cand_spans = buffer_storage_spans(candidate_out)
    if not cand_spans:
        return None
    forb_spans = buffer_storage_spans(forbidden_buffers)
    for f_start, f_end in forb_spans:
        for c_start, c_end in cand_spans:
            if f_start < c_end and c_start < f_end:
                return (
                    f"storage_overlap: {label} storage [0x{c_start:x}, 0x{c_end:x}) overlaps "
                    f"protected input/reference buffer [0x{f_start:x}, 0x{f_end:x})"
                )
    return None


def check_output_layouts(outputs, requirements) -> str | None:
    """Validate declared ``output_layouts`` on raw candidate outputs BEFORE ``.clone()``."""
    if not requirements:
        return None
    outs = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
    for idx, req in enumerate(requirements):
        if isinstance(req, str):
            out_idx, layout = idx, req
        elif isinstance(req, dict):
            out_idx = int(req.get("output_index", idx))
            layout = str(req.get("layout", "contiguous"))
        else:
            out_idx = int(getattr(req, "output_index", idx))
            layout = str(getattr(req, "layout", "contiguous"))
        if layout not in ("contiguous", "column_major"):
            return f"output_layout: unsupported layout requirement {layout!r}"
        if out_idx < 0 or out_idx >= len(outs):
            return f"output_layout: output {out_idx} requires {layout} layout, but output is missing (count={len(outs)})"
        t = outs[out_idx]
        if t is None or not hasattr(t, "shape"):
            return f"output_layout: output {out_idx} requires {layout} layout, got {type(t).__name__}"
        shape = tuple(t.shape)
        strides = tuple(t.stride()) if callable(getattr(t, "stride", None)) else tuple(getattr(t, "strides", ()))
        if layout == "contiguous":
            ok = bool(t.is_contiguous()) if callable(getattr(t, "is_contiguous", None)) else True
        else:
            ok = len(shape) == 2 and len(strides) == 2 and int(strides[0]) == 1
        if not ok:
            return f"output_layout: output {out_idx} requires {layout} layout; got shape={shape}, strides={strides}"
    return None


def check_raw_outputs_integrity(raw_outs, readonly_inputs, output_layouts=(), allowed_alias_indices=()):
    """Check storage-span disjointness (respecting reference-permitted pass-through views)
    and declared stride layouts on raw outputs BEFORE ``.clone()``.
    """
    allowed = set(allowed_alias_indices or ())
    for idx in sorted(detect_overlapping_output_indices(raw_outs, readonly_inputs)):
        if idx not in allowed:
            return f"storage_overlap: out[{idx}] shares underlying storage buffer with input"
    return check_output_layouts(raw_outs, output_layouts)


def _dtype_tag(dt) -> str:
    return str(dt).lower().replace("torch.", "")


def power_of_two_fullscale_divisor(max_abs: float, dtype_str: str = "bfloat16") -> float:
    """Return an exact power-of-two divisor >= 1.0 normalizing floating-point samples into [-1, 1].

    Dividing by 2^k shifts only the IEEE-754 exponent while preserving mantissa bits, signed ULP
    ratios, cosine similarity, and norm ratios, preventing false quantile max_atol rejections when
    1 BF16 ULP on |y| in [8, 16) equals 0.0625 (e.g. softcap=30 AdaLN outputs).
    """
    import math

    low = str(dtype_str or "").lower()
    if any(tok in low for tok in ("int", "bool", "long", "short", "byte")):
        return 1.0
    if not math.isfinite(max_abs) or max_abs <= 1.0:
        return 1.0
    k = int(math.ceil(math.log2(max_abs)))
    if k <= 0:
        return 1.0
    is_fp16 = ("bfloat16" not in low and "bf16" not in low) and ("float16" in low or low in ("fp16", "f16", "torch.half"))
    max_k = 8 if is_fp16 else 60
    return float(2.0 ** min(k, max_k))


def resolve_reference_tolerance(ref_dtype, default_atol: float = 1e-2, default_rtol: float = 1e-2) -> tuple:
    """Derive ``(kind, atol, rtol)`` strictly from the reference tensor's dtype."""
    tag = _dtype_tag(ref_dtype)
    if tag in ("bool", "boolean"):
        return ("boolean", 0.0, 0.0)
    if any(
        tag == k or tag.endswith("." + k)
        for k in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "long", "int", "short", "byte")
    ):
        return ("integer", 0.0, 0.0)
    if "float64" in tag or tag == "double":
        return ("float", 1e-6, 1e-6)
    if "float32" in tag or tag == "float":
        return ("float", 1e-4, 1e-4)
    if "float8_e4m3" in tag:
        return ("float", 1e-2, 0.125)
    if "float8_e5m2" in tag:
        return ("float", 1e-2, 0.25)
    if "float16" in tag or "bfloat16" in tag or "half" in tag:
        return ("float", 1e-2, 1e-2)
    return ("float", float(default_atol), float(default_rtol))


def check_reference_locked_dtype(name: str, got_dtype, want_dtype, allow_float_upcast: bool = False) -> str | None:
    """Enforce discrete kind parity and forbid precision-downgrade tolerance gaming."""
    got_kind, _, _ = resolve_reference_tolerance(got_dtype)
    want_kind, _, _ = resolve_reference_tolerance(want_dtype)
    if got_kind != want_kind:
        return f"dtype_mismatch: {name} output kind mismatch: got {got_dtype} ({got_kind}), expected {want_dtype} ({want_kind})"
    g_tag = _dtype_tag(got_dtype)
    w_tag = _dtype_tag(want_dtype)
    if want_kind == "boolean" and g_tag != w_tag:
        return f"dtype_mismatch: {name} boolean output must remain boolean, got {got_dtype}"
    if want_kind == "float" and g_tag != w_tag:
        g_rank = _FLOAT_PRECISION_RANK.get(g_tag, 0)
        w_rank = _FLOAT_PRECISION_RANK.get(w_tag, 0)
        if g_rank < w_rank or not allow_float_upcast:
            return (
                f"dtype_mismatch: {name} returned {got_dtype} for reference {want_dtype} "
                "(precision downgrade / dtype mismatch not permitted)"
            )
    return None


def is_oom_exception(exc: BaseException) -> bool:
    """Identify CUDA / ROCm HIP allocator out-of-memory refusals without pinning traceback frames."""
    torch = _try_import_torch()
    if torch is not None:
        oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    cls_name = type(exc).__name__.lower()
    if "outofmemory" in cls_name:
        return True
    msg = str(exc).lower()
    return "out of memory" in msg and ("cuda" in msg or "hip" in msg or "rocm" in msg or "alloc" in msg)


def classify_oom_exception(exc: BaseException, side: str) -> tuple:
    """Classify an exception on ``side`` (``'inputs'`` | ``'reference'`` | ``'candidate'``),
    clear ``exc.__traceback__`` to unpin GPU tensor frames, and reclaim cache.
    """
    msg = f"{type(exc).__name__}: {exc}"
    try:
        exc.__traceback__ = None
    except Exception:
        pass
    oom = is_oom_exception(exc)
    if oom:
        torch = _try_import_torch()
        if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        tag_map = {
            "inputs": "inputs_oom",
            "reference": "reference_oom",
            "candidate": "candidate_oom",
        }
        tag = tag_map.get(side, "candidate_oom")
        return (True, tag, f"{tag}: {msg}")
    return (False, "faulted", msg)


_HOST_EVENT_PREFIXES = (
    "aten::",
    "cuda",
    "hip",
    "mc",
    "torch::",
    "autograd::",
    "profiler::",
    "python",
    " record",
    "synchronize",
)


def format_subkernel_hotspots(kernel_times_us, top_k: int = 4) -> str:
    """Aggregate [(kernel_name, duration_us), ...] into a descending % hotspot breakdown."""
    totals = {}
    counts = {}
    for name, dur_us in kernel_times_us or ():
        try:
            val = float(dur_us)
        except Exception:
            continue
        if not name or val <= 0:
            continue
        clean = str(name).strip()
        if not clean:
            continue
        totals[clean] = totals.get(clean, 0.0) + val
        counts[clean] = counts.get(clean, 0) + 1
    total_us = sum(totals.values())
    if total_us <= 0 or not totals:
        return ""
    ranked = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))[: max(1, int(top_k))]
    items = []
    for kname, kus in ranked:
        pct = 100.0 * kus / total_us
        short = kname if len(kname) <= 56 else (kname[:53] + "...")
        items.append(f"{short}={pct:.1f}% ({kus:.1f}us x{counts[kname]})")
    return "hotspots: " + ", ".join(items)


def _capture_triton_event_subkernel_hotspots(run_once_fn, torch, top_k: int = 4) -> str:
    """Zero-privilege GPU stream-event fallback for @triton.jit sub-kernels (works on WSL2 /dev/dxg & locked containers)."""
    if not (hasattr(torch, "cuda") and torch.cuda.is_available()):
        return ""
    try:
        from triton.runtime.jit import JITFunction
    except Exception:
        return ""
    orig_run = getattr(JITFunction, "run", None)
    if not callable(orig_run):
        return ""
    samples_by_slot = {}
    has_sleep = hasattr(torch.cuda, "_sleep")

    for _ in range(3):
        events = []

        def timed_run(self, *args, _events=events, **kwargs):
            # Queue a brief GPU sleep ahead of e0 so Python JIT cache-key hashing completes while
            # the stream is still occupied, measuring pure back-to-back hardware kernel duration.
            if has_sleep:
                torch.cuda._sleep(500_000)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            out = orig_run(self, *args, **kwargs)
            e1.record()
            kname = getattr(self, "__name__", "") or getattr(getattr(self, "fn", None), "__name__", "triton_kernel")
            _events.append((str(kname), e0, e1))
            return out

        try:
            JITFunction.run = timed_run
            run_once_fn()
            torch.cuda.synchronize()
        except Exception:
            return ""
        finally:
            JITFunction.run = orig_run

        for idx, (kname, e0, e1) in enumerate(events):
            try:
                us = float(e0.elapsed_time(e1)) * 1000.0
                if us > 0:
                    samples_by_slot.setdefault((idx, kname), []).append(us)
            except Exception:
                continue

    pairs = []
    for (_, kname), vals in sorted(samples_by_slot.items()):
        vals.sort()
        pairs.append((kname, vals[len(vals) // 2]))
    return format_subkernel_hotspots(pairs, top_k=top_k)


_IMPLICIT_GLUE_OPS = (
    "aten::contiguous",
    "aten::to",
    "aten::_to_copy",
    "aten::copy_",
    "aten::cat",
    "aten::clone",
    "aten::reshape",
)

_COMM_TOKENS = ("nccl", "rccl", "mccl", "sdma", "allreduce", "allgather", "reducescatter")


def _extract_corr_id(args) -> str:
    if not isinstance(args, dict):
        return ""
    for key in ("correlation", "correlation_id", "Correlation", "External id", "external_id"):
        val = args.get(key)
        if val not in (None, "", 0, "0"):
            return str(val)
    return ""


def analyze_kineto_chrome_trace(trace_doc: dict, top_k: int = 4) -> dict:
    """Parse a Kineto / torch.profiler Chrome Trace dict into sub-kernel hotspots, implicit glue %, and comm overlap %."""
    events = (trace_doc or {}).get("traceEvents") or []
    glue_ops = []
    launches = {}
    dev_spans = []
    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        dur = float(ev.get("dur", 0.0) or 0.0)
        if dur <= 0:
            continue
        ts = float(ev.get("ts", 0.0) or 0.0)
        name = str(ev.get("name", "") or "").strip()
        cat = str(ev.get("cat", "") or "").strip()
        nl = name.lower()
        cl = cat.lower()
        pid = str(ev.get("pid", ""))
        tid = str(ev.get("tid", ""))
        corr = _extract_corr_id(ev.get("args"))

        if "cpu_op" in cl or nl.startswith("aten::"):
            if any(nl == op or nl.startswith(op + "(") for op in _IMPLICIT_GLUE_OPS):
                glue_ops.append((pid, tid, ts, ts + dur, name))
            continue

        is_runtime = (
            "runtime" in cl
            or "driver" in cl
            or "launchkernel" in nl
            or "mclaunch" in nl
            or "culaunch" in nl
            or "hipmodulelaunch" in nl
            or "memcpyasync" in nl
        )
        if is_runtime:
            if corr:
                launches[corr] = (pid, tid, ts, ts + dur)
            continue

        if any(tok in cl for tok in ("host", "cpu", "python", "sync")):
            continue

        is_comm = any(tok in nl or tok in cl for tok in _COMM_TOKENS)
        is_memcpy = "gpu_memcpy" in cl or "memcpy dtod" in nl or "catarraybatchedcopy" in nl
        is_dev = "kernel" in cl or "gpu" in cl or "device" in cl or is_comm or is_memcpy
        if not is_dev:
            continue
        dev_spans.append({
            "name": name,
            "tid": tid,
            "start": ts,
            "end": ts + dur,
            "dur": dur,
            "corr": corr,
            "is_comm": is_comm,
            "is_glue": is_memcpy and "catarraybatchedcopy" in nl,
            "glue_op": "aten::cat" if (is_memcpy and "catarraybatchedcopy" in nl) else "",
        })

    if not dev_spans:
        return {"summary": "", "implicit_glue_pct": 0.0, "comm_overlap_pct": 0.0, "glue_ops": []}

    corr_glue = {}
    for corr, (lpid, ltid, lstart, lend) in launches.items():
        for gpid, gtid, gstart, gend, gname in glue_ops:
            if gpid == lpid and gtid == ltid and lstart >= gstart and lend <= gend + 1.0:
                corr_glue[corr] = gname
                break

    total_us = 0.0
    glue_us = 0.0
    compute_us = 0.0
    overlap_us = 0.0
    glue_names = []
    pairs = []
    for sp in dev_spans:
        if sp["corr"] in corr_glue:
            sp["is_glue"] = True
            sp["glue_op"] = corr_glue[sp["corr"]]
        total_us += sp["dur"]
        pairs.append((sp["name"], sp["dur"]))
        if sp["is_glue"]:
            glue_us += sp["dur"]
            if sp["glue_op"] and sp["glue_op"] not in glue_names:
                glue_names.append(sp["glue_op"])
        if not sp["is_comm"]:
            compute_us += sp["dur"]

    for c in dev_spans:
        if c["is_comm"]:
            continue
        comms = sorted((m["start"], m["end"]) for m in dev_spans if m["is_comm"] and not (m["tid"] and m["tid"] == c["tid"]))
        covered = c["start"]  # concurrent copies cover the same time once
        for start, end in comms:
            start, end = max(start, covered), min(end, c["end"])
            if end > start:
                overlap_us += end - start
                covered = end

    glue_pct = (100.0 * glue_us / total_us) if total_us > 0 else 0.0
    comm_pct = min(100.0, (100.0 * overlap_us / compute_us)) if compute_us > 0 else 0.0
    summary = format_subkernel_hotspots(pairs, top_k=top_k)
    if glue_pct >= 5.0:
        via = f" via {','.join(glue_names[:2])}" if glue_names else ""
        summary += f"; implicit_glue: {glue_pct:.1f}% ({glue_us:.1f}us{via})"
    if comm_pct > 25.0:
        summary += f"; comm_overlap: {comm_pct:.1f}%"
    return {
        "summary": summary,
        "implicit_glue_pct": glue_pct,
        "comm_overlap_pct": comm_pct,
        "glue_ops": glue_names,
    }


def capture_torch_subkernel_hotspots(run_once_fn, top_k: int = 4) -> str:
    """Best-effort device sub-kernel hotspot capture via Kineto Chrome Trace + key_averages + Triton event fallback."""
    torch = _try_import_torch()
    if torch is None:
        return ""
    try:
        from torch.profiler import ProfilerActivity, profile
    except Exception:
        return _capture_triton_event_subkernel_hotspots(run_once_fn, torch, top_k=top_k)
    acts = [ProfilerActivity.CPU]
    if hasattr(ProfilerActivity, "CUDA"):
        acts.append(ProfilerActivity.CUDA)
    if hasattr(ProfilerActivity, "PrivateUse1"):
        try:
            acts.append(ProfilerActivity.PrivateUse1)
        except Exception:
            pass
    try:
        with profile(activities=acts, record_shapes=False) as prof:
            run_once_fn()
            if hasattr(torch, "cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
        try:
            import json
            import tempfile

            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                trace_path = tf.name
            try:
                prof.export_chrome_trace(trace_path)
                with open(trace_path, "r", encoding="utf-8") as rf:
                    tdoc = json.load(rf)
                krep = analyze_kineto_chrome_trace(tdoc, top_k=top_k)
                if krep.get("summary"):
                    return krep["summary"]
            finally:
                try:
                    os.unlink(trace_path)
                except OSError:
                    pass
        except Exception:
            pass
        pairs = []
        for evt in prof.key_averages():
            name = str(getattr(evt, "key", "") or getattr(evt, "name", "") or "").strip()
            low = name.lower()
            if not name or any(low.startswith(pfx) for pfx in _HOST_EVENT_PREFIXES):
                continue
            dev_us = float(
                getattr(evt, "self_device_time_total", 0.0)
                or getattr(evt, "self_cuda_time_total", 0.0)
                or getattr(evt, "device_time_total", 0.0)
                or getattr(evt, "cuda_time_total", 0.0)
                or 0.0
            )
            is_dev = str(getattr(evt, "device_type", "")).upper().endswith(("CUDA", "HIP", "PRIVATEUSE1", "XPU"))
            if dev_us > 0 and (is_dev or "::" not in name):
                cnt = max(1, int(getattr(evt, "count", 1) or 1))
                per_call = dev_us / cnt
                for _ in range(cnt):
                    pairs.append((name, per_call))
        hot = format_subkernel_hotspots(pairs, top_k=top_k)
        if hot:
            return hot
    except Exception:
        pass
    return _capture_triton_event_subkernel_hotspots(run_once_fn, torch, top_k=top_k)


def export_lowered_ir_artifacts(search_roots, out_cache_dir: str, max_files: int = 2) -> list:
    """Copy representative lowered IR files (.dlink-asm/.amdgcn/.ptx/.ttgir) into out_cache_dir."""
    import shutil

    if not out_cache_dir:
        return []
    try:
        os.makedirs(out_cache_dir, exist_ok=True)
    except Exception:
        return []
    ext_prio = (
        (".maca_asm", 1),
        (".dlink-asm", 1),
        (".maca.s", 1),
        (".amdgcn", 2),
        (".ptx", 2),
        (".ttgir", 3),
    )
    found = []
    out_abs = os.path.abspath(out_cache_dir)
    for root in search_roots or ():
        if not root or not os.path.exists(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                low = fn.lower()
                prio = None
                for ext, p in ext_prio:
                    if low.endswith(ext):
                        prio = p
                        break
                if prio is None:
                    continue
                full = os.path.abspath(os.path.join(dirpath, fn))
                try:
                    sz = os.path.getsize(full)
                except OSError:
                    continue
                if sz <= 0 or sz > 4 * 1024 * 1024:
                    continue
                found.append((prio, -sz, full, fn))
    if not found:
        return []
    found.sort()
    exported = []
    seen_names = set()
    for _, _, src_path, fn in found:
        if len(exported) >= max(1, int(max_files)):
            break
        if fn in seen_names:
            continue
        seen_names.add(fn)
        if os.path.dirname(src_path) == out_abs:
            exported.append(src_path)
            continue
        dst_path = os.path.join(out_abs, fn)
        try:
            if os.path.abspath(src_path) != os.path.abspath(dst_path):
                shutil.copy2(src_path, dst_path)
            exported.append(dst_path)
        except Exception:
            continue
    return exported


# ---------------------------------------------------------------------------
# Graph Capture compatibility verification (CUDA / HIP / MACA Graph replay)
# ---------------------------------------------------------------------------

def _default_as_tuple(res) -> tuple:
    if isinstance(res, dict):
        return tuple(res[k] for k in sorted(res.keys()))
    if isinstance(res, (tuple, list)):
        return tuple(res)
    return (res,)


def _default_graph_compare(label: str, got_t, want_t) -> str | None:
    if getattr(got_t, "shape", None) != getattr(want_t, "shape", None):
        return f"{label}: shape {tuple(got_t.shape)} != {tuple(want_t.shape)}"
    dt_err = check_reference_locked_dtype(label, got_t.dtype, want_t.dtype)
    if dt_err:
        return dt_err
    if int(got_t.numel()) == 0:
        return None
    kind, atol, rtol = resolve_reference_tolerance(want_t.dtype)
    g = got_t.detach().cpu()
    w = want_t.detach().cpu()
    if kind in ("boolean", "integer"):
        if not bool((g == w).all().item()):
            bad = int((g != w).sum().item())
            return f"{label}: {bad}/{int(g.numel())} discrete elements mismatch after graph replay"
        return None
    gf = g.float()
    wf = w.float()
    both_inf = (gf == wf) & (gf.isinf() & wf.isinf())
    nan_bad = gf.isnan() != wf.isnan()
    inf_bad = (gf.isinf() != wf.isinf()) | (gf.isinf() & wf.isinf() & (gf != wf))
    if bool((nan_bad | inf_bad).any().item()):
        return f"{label}: NaN/Inf mismatch after graph replay"
    diff = (gf - wf).abs()
    diff[both_inf] = 0.0
    tol = atol + rtol * wf.abs()
    bad_mask = diff > tol
    bad_mask[both_inf] = False
    if bool(bad_mask.any().item()):
        mx = float(diff[bad_mask].max().item())
        return f"{label}: max_abs_err={mx:.4g} exceeds atol={atol} rtol={rtol} after graph replay"
    return None


def _tensor_values_differ(a, b, torch_mod) -> bool:
    if getattr(a, "shape", None) != getattr(b, "shape", None) or getattr(a, "dtype", None) != getattr(b, "dtype", None):
        return True
    eq_fn = getattr(torch_mod, "equal", None)
    if callable(eq_fn):
        try:
            return not bool(eq_fn(a.detach().cpu(), b.detach().cpu()))
        except Exception:
            pass
    if hasattr(a, "values") and hasattr(b, "values"):
        return list(a.values) != list(b.values)
    if hasattr(a, "tolist") and hasattr(b, "tolist"):
        try:
            return a.detach().cpu().tolist() != b.detach().cpu().tolist()
        except Exception:
            pass
    return False


def _clone_input_map(inputs: dict, torch_mod) -> dict:
    cloned = {}
    for k, v in (inputs or {}).items():
        if torch_mod.is_tensor(v):
            cloned[k] = v.detach().clone()
        else:
            cloned[k] = v
    return cloned


def make_mutated_graph_inputs(inputs: dict, seed_offset: int = DEFAULT_QUERY_B_SEED_OFFSET, torch_mod=None) -> dict:
    """Create a deterministic mutated copy of ``inputs`` suitable for in-place ``copy_`` graph replay.

    Floating-point tensors receive deterministic scaled perturbations (preserving finiteness and dtype);
    integer/boolean tensors remain unchanged unless already supplied by the caller's Set B, keeping index
    ranges valid without risking OOB reads.
    """
    torch = torch_mod if torch_mod is not None else _try_import_torch()
    if torch is None:
        return dict(inputs or {})
    mutated = {}
    for idx, (k, v) in enumerate(sorted((inputs or {}).items())):
        if not torch.is_tensor(v):
            mutated[k] = v
            continue
        if v.is_floating_point() and int(v.numel()) > 0:
            gen = torch.Generator(device=v.device)
            gen.manual_seed(int(seed_offset) + idx * 131)
            noise = (torch.randn(v.shape, generator=gen, device=v.device, dtype=torch.float32) * 0.25).to(v.dtype)
            mutated[k] = (v.detach().float() * -0.75 + noise.float()).to(v.dtype)
        else:
            mutated[k] = v.detach().clone()
    return mutated


def check_graph_capture(
    fn,
    inputs: dict,
    *,
    compare_fn=None,
    mutate_inputs: dict | None = None,
    warmup: int = 2,
    replay_rounds: int = 2,
    allowed_alias_indices=(),
    as_tuple_fn=None,
    torch_mod=None,
    require_cuda: bool = True,
) -> tuple[bool, str | None, dict]:
    """Capture ``fn(**inputs)`` in a CUDA/HIP/MACA Graph and verify zero-sync capture plus
    numerical equivalence across repeated replays including in-place ``copy_`` input mutation.

    Returns ``(passed, error_message, metadata_dict)``.
    """
    torch = torch_mod if torch_mod is not None else _try_import_torch()
    if torch is None:
        msg = "graph_capture: PyTorch is not available"
        return (not require_cuda, msg if require_cuda else None, {"passed": not require_cuda, "skipped": not require_cuda})

    cuda = getattr(torch, "cuda", None)
    if cuda is None or not cuda.is_available():
        msg = "graph_capture: CUDA/HIP/MACA device is not available"
        return (not require_cuda, msg if require_cuda else None, {"passed": not require_cuda, "skipped": not require_cuda})

    unpack = as_tuple_fn or _default_as_tuple
    cmp_fn = compare_fn or _default_graph_compare

    static_inputs = _clone_input_map(inputs, torch)
    if mutate_inputs is None:
        mut_src = make_mutated_graph_inputs(static_inputs, torch_mod=torch)
    else:
        mut_src = {}
        for k, v in static_inputs.items():
            if k in mutate_inputs and torch.is_tensor(v) and torch.is_tensor(mutate_inputs[k]):
                mv = mutate_inputs[k]
                if mv.shape == v.shape and mv.dtype == v.dtype:
                    mut_src[k] = mv.detach().to(device=v.device).clone()
                else:
                    mut_src[k] = v.detach().clone()
            elif k in mutate_inputs and not torch.is_tensor(v):
                mut_src[k] = mutate_inputs[k]
            elif torch.is_tensor(v):
                mut_src[k] = v.detach().clone()
            else:
                mut_src[k] = v

    # Keep an isolated pristine copy of Set A for input-pointer/value bookkeeping and eager Set B ref.
    set_a_clone = _clone_input_map(static_inputs, torch)
    eager_b_inputs = _clone_input_map(mut_src, torch)
    static_ptrs = {k: int(v.data_ptr()) for k, v in static_inputs.items() if torch.is_tensor(v)}

    # Check if mutated set actually differs on at least one non-empty tensor.
    mutated_keys = []
    for k, v in set_a_clone.items():
        if torch.is_tensor(v) and k in mut_src and torch.is_tensor(mut_src[k]) and int(v.numel()) > 0:
            if _tensor_values_differ(v, mut_src[k], torch):
                mutated_keys.append(k)

    capture_stream = cuda.Stream()
    meta: dict = {
        "passed": False,
        "replays": 0,
        "mutated_replay_verified": False,
        "zero_host_sync": True,
        "sync_violation": False,
        "captured_output_count": 0,
    }
    graph_obj = None
    try:
        with torch.no_grad():
            capture_stream.wait_stream(cuda.current_stream())
            with cuda.stream(capture_stream):
                for _ in range(max(1, int(warmup))):
                    unpack(fn(**static_inputs))
            capture_stream.synchronize()

            # Compute eager reference A on an isolated input clone before capture.
            eager_a_inputs = _clone_input_map(set_a_clone, torch)
            eager_a = [t.detach().clone() for t in unpack(fn(**eager_a_inputs))]
            cuda.synchronize()
            del eager_a_inputs

            # Capture static execution graph (any .item()/.cpu()/.tolist()/illegal sync raises here).
            for k, v in set_a_clone.items():
                if torch.is_tensor(v):
                    static_inputs[k].copy_(v)
            graph_obj = cuda.CUDAGraph()
            with cuda.graph(graph_obj, stream=capture_stream):
                raw_captured = unpack(fn(**static_inputs))
            cuda.synchronize()
    except Exception as exc:
        meta["sync_violation"] = True
        meta["zero_host_sync"] = False
        msg = f"graph_capture: capture failed ({type(exc).__name__}: {exc})"
        return False, msg, meta

    if not raw_captured or any(not torch.is_tensor(t) for t in raw_captured):
        msg = "graph_capture: captured callable returned no valid tensor outputs"
        return False, msg, meta
    meta["captured_output_count"] = len(raw_captured)

    # Reject dynamic pointer drift on static inputs and detect input-aliased outputs before poisoning.
    overlapped = detect_overlapping_output_indices(raw_captured, static_inputs)
    allowed_alias = set(allowed_alias_indices or ())
    illegal_alias = sorted(overlapped - allowed_alias)
    if illegal_alias:
        msg = f"graph_capture: captured output indices {illegal_alias} alias read-only input storage"
        return False, msg, meta

    def _poison_outputs(outs):
        for idx, t in enumerate(outs):
            if idx in overlapped or not torch.is_tensor(t) or int(t.numel()) == 0:
                continue
            try:
                if t.is_floating_point():
                    t.fill_(float("nan"))
                elif getattr(t, "dtype", None) == getattr(torch, "bool", None):
                    t.fill_(False)
                else:
                    t.fill_(-12345)
            except Exception:
                continue

    def _compare_outputs(tag: str, got_list, want_list) -> str | None:
        if len(got_list) != len(want_list):
            return f"graph_capture[{tag}]: output count {len(got_list)} != {len(want_list)}"
        for idx, (gt, wt) in enumerate(zip(got_list, want_list)):
            err = cmp_fn(f"graph_capture[{tag}].out{idx}", gt, wt)
            if err:
                return err
        return None

    try:
        with torch.no_grad():
            # Replay 1: exact same inputs A after poisoning non-aliased output slots.
            _poison_outputs(raw_captured)
            graph_obj.replay()
            cuda.synchronize()
            meta["replays"] += 1
            err_a = _compare_outputs("replay_A", raw_captured, eager_a)
            if err_a:
                return False, err_a, meta

            # Replay 2..N: in-place copy_ of mutated inputs B into captured static addresses.
            if int(replay_rounds) >= 2:
                eager_b = [t.detach().clone() for t in unpack(fn(**eager_b_inputs))]
                cuda.synchronize()
                for k, v in mut_src.items():
                    if torch.is_tensor(v) and k in static_inputs and torch.is_tensor(static_inputs[k]):
                        static_inputs[k].copy_(v)
                        if int(static_inputs[k].data_ptr()) != static_ptrs.get(k):
                            return False, f"graph_capture: static input '{k}' backing address drifted across replay", meta
                _poison_outputs(raw_captured)
                graph_obj.replay()
                cuda.synchronize()
                meta["replays"] += 1
                err_b = _compare_outputs("replay_B_mutated", raw_captured, eager_b)
                if err_b:
                    return False, err_b, meta
                meta["mutated_replay_verified"] = bool(mutated_keys)

                # Additional stability replays (if requested > 2).
                for r_idx in range(2, int(replay_rounds)):
                    target_src = set_a_clone if r_idx % 2 == 0 else mut_src
                    target_want = eager_a if r_idx % 2 == 0 else eager_b
                    for k, v in target_src.items():
                        if torch.is_tensor(v) and k in static_inputs and torch.is_tensor(static_inputs[k]):
                            static_inputs[k].copy_(v)
                    _poison_outputs(raw_captured)
                    graph_obj.replay()
                    cuda.synchronize()
                    meta["replays"] += 1
                    err_r = _compare_outputs(f"replay_{r_idx}", raw_captured, target_want)
                    if err_r:
                        return False, err_r, meta
    except Exception as exc:
        meta["sync_violation"] = True
        meta["zero_host_sync"] = False
        return False, f"graph_capture: replay failed ({type(exc).__name__}: {exc})", meta
    finally:
        del graph_obj

    meta["passed"] = True
    return True, None, meta


# ---------------------------------------------------------------------------
# Zipfian skewed routing & extreme ragged sequence-length workload generators
# ---------------------------------------------------------------------------

def sample_zipfian_probabilities(num_items: int, alpha: float = 1.25) -> list[float]:
    """Return normalized Zipfian probabilities ``p_r ∝ 1 / r^alpha`` for ranks ``1..num_items``."""
    n = int(num_items)
    a = float(alpha)
    if n < 1:
        raise ValueError(f"num_items must be >= 1, got {n}")
    if a <= 0.0:
        raise ValueError(f"alpha must be > 0, got {a}")
    weights = [1.0 / (float(rank) ** a) for rank in range(1, n + 1)]
    total = sum(weights)
    return [w / total for w in weights]


def _weighted_sample_without_replacement(items: list[int], weights: list[float], k: int, rng) -> list[int]:
    """Efraimidis-Spirakis weighted sampling without replacement (pure Python stdlib)."""
    import math

    if k > len(items):
        raise ValueError(f"cannot sample k={k} distinct items from pool of size {len(items)}")
    keys = []
    for item, w in zip(items, weights):
        if w <= 0.0:
            continue
        u = max(1e-12, rng.random())
        keys.append((math.log(u) / w, item))
    keys.sort(reverse=True)
    return [item for _, item in keys[:k]]


def summarize_routing_skew(topk_ids: list[list[int]], num_experts: int) -> dict:
    """Summarize load congestion and empty-expert degeneracy for a 2D ``[tokens, top_k]`` assignment."""
    e = int(num_experts)
    if e < 1:
        raise ValueError(f"num_experts must be >= 1, got {e}")
    counts = [0] * e
    total_assign = 0
    for row in topk_ids or ():
        for eid in row:
            iv = int(eid)
            if 0 <= iv < e:
                counts[iv] += 1
                total_assign += 1
    active = sum(1 for c in counts if c > 0)
    empty = e - active
    ordered = sorted(counts, reverse=True)
    top1 = ordered[0] if ordered else 0
    top10_k = max(1, (e + 9) // 10)
    top10_sum = sum(ordered[:top10_k])
    mean_all = float(total_assign) / float(e) if e > 0 else 0.0
    mean_active = float(total_assign) / float(active) if active > 0 else 0.0
    return {
        "num_experts": e,
        "total_assignments": total_assign,
        "active_experts": active,
        "empty_experts": empty,
        "max_expert_load": top1,
        "mean_expert_load": mean_all,
        "mean_active_load": mean_active,
        "imbalance_ratio": (float(top1) / mean_all) if mean_all > 0.0 else 0.0,
        "top1_share": (float(top1) / float(total_assign)) if total_assign > 0 else 0.0,
        "top10pct_share": (float(top10_sum) / float(total_assign)) if total_assign > 0 else 0.0,
        "counts": counts,
    }


def build_zipfian_topk_ids(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    *,
    alpha: float = 1.25,
    seed: int = 20261226,
    empty_expert_fraction: float = 0.25,
) -> list[list[int]]:
    """Build deterministic ``[num_tokens, top_k]`` Zipfian-skewed distinct expert IDs.

    Combines power-law hot-expert congestion (``alpha`` typically in ``[1.1, 1.5]``) with explicit
    empty-expert degeneracy (``empty_expert_fraction`` experts guaranteed to receive zero tokens).
    Ranks are deterministically permuted across expert IDs so kernels cannot assume expert 0 is hot.
    """
    import random

    t = int(num_tokens)
    e = int(num_experts)
    k = int(top_k)
    if t < 1 or e < 1 or k < 1 or k > e:
        raise ValueError(f"invalid (num_tokens={t}, num_experts={e}, top_k={k})")
    rng = random.Random(int(seed) ^ (e * 1000003) ^ int(round(float(alpha) * 1000)))
    max_empty = max(0, e - k)
    n_empty = min(max_empty, max(0, int(round(e * float(empty_expert_fraction)))))
    perm = list(range(e))
    rng.shuffle(perm)
    active_pool = perm[: e - n_empty]
    probs = sample_zipfian_probabilities(len(active_pool), alpha=float(alpha))
    rows = []
    for _ in range(t):
        rows.append(_weighted_sample_without_replacement(active_pool, probs, k, rng))
    return rows


def build_zipfian_gating_logits(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    *,
    alpha: float = 1.25,
    seed: int = 20261226,
    empty_expert_fraction: float = 0.25,
) -> list[list[float]]:
    """Build fp32 ``[num_tokens, num_experts]`` gating logits inducing Zipfian hot/empty routing."""
    import random

    topk_rows = build_zipfian_topk_ids(
        num_tokens,
        num_experts,
        top_k,
        alpha=alpha,
        seed=seed,
        empty_expert_fraction=empty_expert_fraction,
    )
    rng = random.Random(int(seed) + 4242)
    e = int(num_experts)
    empty_mask = [True] * e
    for row in topk_rows:
        for eid in row:
            empty_mask[eid] = False
    logits = []
    for row in topk_rows:
        base = [rng.gauss(0.0, 0.4) for _ in range(e)]
        for idx in range(e):
            if empty_mask[idx]:
                base[idx] = -20.0 + rng.uniform(-1.0, 0.0)
        for rank, eid in enumerate(row):
            # Maintain natural descending margin inside selected top_k so softmax weights remain nontrivial.
            base[eid] = 6.0 - 0.15 * float(rank) + rng.uniform(-0.04, 0.04)
        logits.append(base)
    return logits


def build_extreme_ragged_seqlens(
    batch_size: int,
    total_budget: int,
    *,
    seed: int = 20261226,
    include_empty: bool = False,
    hot_share: float = 0.75,
) -> list[int]:
    """Build an extreme long-short mixed ``seqlens`` vector within ``total_budget``.

    Concentrates ``hot_share`` of the KV budget into 1–2 long straggler sequences while keeping the
    remaining batch at short decode lengths (1..16 tokens, plus optional ``0`` empty sequence),
    exposing load-imbalance bugs from uniform ``avg_seq`` split-KV heuristics.
    """
    import random

    b = int(batch_size)
    budget = int(total_budget)
    if b < 1:
        raise ValueError(f"batch_size must be >= 1, got {b}")
    if budget < (0 if include_empty else b):
        raise ValueError(f"total_budget={budget} too small for batch_size={b} (include_empty={include_empty})")
    if b == 1:
        return [budget]

    rng = random.Random(int(seed) ^ (b * 2654435761))
    min_each = 0 if include_empty else 1
    lens = [min_each] * b
    rem = budget - sum(lens)

    order = list(range(b))
    rng.shuffle(order)

    # Guarantee at least one explicit empty sequence when requested and budget allows non-empty straggler.
    cursor = 0
    if include_empty and b >= 3 and rem >= 1:
        lens[order[cursor]] = 0
        cursor += 1

    # Always keep a non-empty last slot or straggler so CSR tail offsets stay exercised.
    hot_idx = order[cursor]
    cursor += 1
    rem_slots = order[cursor:]
    want_hot = int(round(budget * max(0.5, min(0.95, float(hot_share)))))
    hot_add = max(0, min(rem, want_hot - lens[hot_idx]))
    lens[hot_idx] += hot_add
    rem -= hot_add

    # Distribute remaining budget across short decode slots (1..16) with occasional medium tail.
    for idx in rem_slots:
        if rem <= 0:
            break
        cap = min(rem, 16 if rng.random() < 0.85 else 64)
        add = rng.randint(0, cap)
        lens[idx] += add
        rem -= add
    if rem > 0:
        lens[hot_idx] += rem
    # Place non-zero sentinel at the final index if all trailing slots ended up empty.
    if lens[-1] == 0 and max(lens) > 0:
        swap_i = lens.index(max(lens))
        lens[swap_i], lens[-1] = lens[-1], lens[swap_i]
    return lens


def build_skewed_sparse_indices(
    num_tokens: int,
    topk: int,
    num_pages: int,
    page_size: int = 64,
    *,
    alpha: float = 1.3,
    empty_token_rows: int = 0,
    empty_block_prob: float = 0.25,
    block_n: int = 64,
    seed: int = 20261226,
) -> list[list[int]]:
    """Build ``[num_tokens, topk]`` Zipfian hot-page clustered sparse KV indices with ``-1`` padding.

    Exercises both hot-page cache skew and data-dependent all-masked tile skip branches (e.g.
    ``if tl.sum(valid) > 0:`` in DSA sparse attention).
    """
    import random

    t = int(num_tokens)
    k = int(topk)
    npages = max(1, int(num_pages))
    ps = max(1, int(page_size))
    total_slots = npages * ps
    if t < 1 or k < 1:
        raise ValueError(f"invalid (num_tokens={t}, topk={k})")
    rng = random.Random(int(seed) ^ (t * 65537) ^ k)
    page_pool = list(range(npages))
    rng.shuffle(page_pool)
    page_probs = sample_zipfian_probabilities(npages, alpha=float(alpha))
    # Cumulative distribution for O(log P) draw.
    cdf = []
    acc = 0.0
    for p in page_probs:
        acc += p
        cdf.append(acc)
    cdf[-1] = 1.0

    import bisect

    def _draw_slot():
        u = rng.random()
        pi = bisect.bisect_left(cdf, u)
        if pi >= npages:
            pi = npages - 1
        return (page_pool[pi] * ps + rng.randrange(ps)) % total_slots

    rows = []
    bn = max(1, int(block_n))
    for r in range(t):
        if r < int(empty_token_rows):
            row = [-1] * k
            # Leave 1 valid entry so online softmax lse stays finite when definition assumes >=1 valid key.
            row[0] = _draw_slot()
            rows.append(row)
            continue
        row = []
        for b0 in range(0, k, bn):
            width = min(bn, k - b0)
            if b0 > 0 and rng.random() < float(empty_block_prob):
                row.extend([-1] * width)
            else:
                for _ in range(width):
                    row.append(_draw_slot())
        rows.append(row)
    return rows


def evaluate_skew_degradation(
    uniform_ctrl_us: float,
    uniform_cand_us: float,
    skew_ctrl_us: float,
    skew_cand_us: float,
    *,
    max_retention_drop: float = 0.25,
) -> dict:
    """Compare candidate speedup retention under uniform vs Zipfian/ragged skewed workloads.

    Flags ``uniform_overfit=True`` when the candidate's speedup relative to control collapses by
    more than ``max_retention_drop`` (default 25%) on skewed inputs (mirroring the RSI-Kernel KDA
    1.36x -> 1.00x regression).
    """
    u_sp = float(uniform_ctrl_us) / float(uniform_cand_us)
    s_sp = float(skew_ctrl_us) / float(skew_cand_us)
    retention = (s_sp / u_sp) if u_sp > 0.0 else 0.0
    overfit = (u_sp > 1.05) and (retention < (1.0 - float(max_retention_drop)))
    return {
        "uniform_speedup": u_sp,
        "skew_speedup": s_sp,
        "retention_ratio": retention,
        "cand_skew_slowdown": float(skew_cand_us) / float(uniform_cand_us),
        "uniform_overfit": overfit,
    }


def extract_triton_compile_metadata(mod=None, cache_dir: str = "") -> dict:
    """Extract max n_regs, n_spills, and shared_bytes from live Triton JIT caches and TRITON_CACHE_DIR."""
    import re as _re

    max_regs = None
    max_spills = None
    max_shared = None

    def bump_int(cur, val):
        if val is None:
            return cur
        try:
            iv = int(val)
        except Exception:
            return cur
        if iv < 0:
            return cur
        return iv if cur is None else max(cur, iv)

    if mod is not None:
        seen_objs = set()
        stack = list(getattr(mod, "__dict__", {}).values())
        while stack:
            obj = stack.pop()
            oid = id(obj)
            if oid in seen_objs:
                continue
            seen_objs.add(oid)
            if hasattr(obj, "n_regs") and hasattr(obj, "n_spills"):
                max_regs = bump_int(max_regs, getattr(obj, "n_regs", None))
                max_spills = bump_int(max_spills, getattr(obj, "n_spills", None))
                meta = getattr(obj, "metadata", None)
                if meta is not None:
                    max_shared = bump_int(max_shared, getattr(meta, "shared", None))
            dev_caches = getattr(obj, "device_caches", None)
            if isinstance(dev_caches, dict):
                for entry in dev_caches.values():
                    cdict = entry[0] if isinstance(entry, tuple) and entry else entry
                    if isinstance(cdict, dict):
                        stack.extend(cdict.values())
            raw_cache = getattr(obj, "cache", None)
            if isinstance(raw_cache, dict):
                for v in raw_cache.values():
                    if isinstance(v, dict):
                        stack.extend(v.values())
                    else:
                        stack.append(v)

    root = cache_dir or os.environ.get("TRITON_CACHE_DIR", "")
    if root and os.path.isdir(root):
        for meta_p in sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
            try:
                with open(meta_p) as f:
                    m = json.load(f)
            except Exception:
                continue
            if isinstance(m, dict) and ("shared" in m or "num_warps" in m):
                if "shared" in m:
                    max_shared = bump_int(max_shared, m.get("shared"))
                if "n_regs" in m:
                    max_regs = bump_int(max_regs, m.get("n_regs"))
                if "n_spills" in m:
                    max_spills = bump_int(max_spills, m.get("n_spills"))
        if max_regs is None:
            ptx_reg_re = _re.compile(r"\.reg\s+\.[A-Za-z0-9_]+\s+%[A-Za-z0-9_]+<(\d+)>")
            ptx_local_re = _re.compile(r"\.local\s+\.align\s+\d+\s+\.b8\s+[A-Za-z0-9_$]+\[(\d+)\]")
            for ptx_p in sorted(glob.glob(os.path.join(root, "**", "*.ptx"), recursive=True))[:8]:
                try:
                    txt = open(ptx_p, errors="ignore").read()
                except Exception:
                    continue
                regs = sum(int(m.group(1)) for m in ptx_reg_re.finditer(txt))
                if regs > 0:
                    max_regs = bump_int(max_regs, min(255, regs))
                spills = sum(int(m.group(1)) for m in ptx_local_re.finditer(txt))
                max_spills = bump_int(max_spills, spills)
        for amd_p in sorted(glob.glob(os.path.join(root, "**", "*.amdgcn"), recursive=True))[:8]:
            try:
                txt = open(amd_p, errors="ignore").read()
            except Exception:
                continue
            for ln in txt.splitlines():
                low = ln.lower()
                if "vgpr_count:" in low:
                    max_regs = bump_int(max_regs, ln.split(":")[-1].strip())
                elif "private_segment_fixed_size:" in low:
                    max_spills = bump_int(max_spills, ln.split(":")[-1].strip())
                elif "scratchsize:" in low:
                    max_spills = bump_int(max_spills, ln.split(":")[-1].strip())

    out = {}
    if max_regs is not None:
        out["n_regs"] = max_regs
    if max_spills is not None:
        out["n_spills"] = max_spills
    if max_shared is not None:
        out["shared_bytes"] = max_shared
    return out


# ---------------------------------------------------------------------------
# Shared nvbench / FlashInfer-grade GPU timing primitives (CUDA / ROCm / MACA)
# ---------------------------------------------------------------------------

DEFAULT_GPU_PRELOAD_SECONDS = 0.2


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
    return [(os.path.basename(p), sha256_file(p)) for p in sorted(files)]


def bitwise_tensor_digest(t, exclude_first_dim_indices=None) -> str:
    """Compute a full-buffer SHA-256 byte digest over tensor ``t`` (zero sub-sampling blindspots).

    When ``exclude_first_dim_indices`` is provided (e.g. active write page IDs in a Paged KV cache),
    those outer slices along dim 0 are masked out before hashing so only inactive/historical pages
    are enforced as read-only.
    """
    torch = _try_import_torch()
    if torch is None or not torch.is_tensor(t):
        if isinstance(t, (bytes, bytearray, memoryview)):
            h = hashlib.sha256(b"bytes:")
            h.update(bytes(t))
            return h.hexdigest()
        if isinstance(t, (list, tuple)) and exclude_first_dim_indices:
            excl = {int(i) for i in exclude_first_dim_indices if 0 <= int(i) < len(t)}
            filtered = [row for idx, row in enumerate(t) if idx not in excl]
            return hashlib.sha256(repr(filtered).encode("utf-8")).hexdigest()
        return hashlib.sha256(repr(t).encode("utf-8")).hexdigest()
    if t.numel() == 0:
        return hashlib.sha256(f"empty:{tuple(t.shape)}:{t.dtype}".encode("utf-8")).hexdigest()
    c = t.detach().contiguous()
    if exclude_first_dim_indices and c.dim() >= 1:
        excl = {int(i) for i in exclude_first_dim_indices if 0 <= int(i) < int(c.shape[0])}
        if excl:
            keep = [i for i in range(int(c.shape[0])) if i not in excl]
            if not keep:
                return hashlib.sha256(f"all_active:{tuple(c.shape)}:{c.dtype}".encode("utf-8")).hexdigest()
            idx_t = torch.tensor(keep, dtype=torch.long, device=c.device)
            c = c.index_select(0, idx_t).contiguous()
    flat_u8 = c.reshape(-1).view(torch.uint8)
    nbytes = int(flat_u8.numel())
    if c.is_cuda and nbytes > (4 << 20):
        n_i64 = nbytes // 8
        lanes = 4096
        n_rows = n_i64 // lanes
        body_i64 = flat_u8[: n_rows * lanes * 8].view(torch.int64).reshape(n_rows, lanes)
        row_idx = torch.arange(1, n_rows + 1, device=c.device, dtype=torch.int64).unsqueeze(1)
        lane_sum = lane_xor = 0
        for rows, idx in zip(body_i64.split(2048), row_idx.split(2048)):  # 64 MiB at a time: the inputs can fill the GPU
            lane_sum = lane_sum + (rows * (idx * 2685821657736338717 + 1)).sum(dim=0)
            lane_xor = lane_xor + (rows ^ (idx * (-7046029254386353131))).sum(dim=0)
        tail_bytes = flat_u8[n_rows * lanes * 8 :].cpu().numpy()
        h = hashlib.sha256()
        h.update(f"gpu64:{tuple(t.shape)}:{t.dtype}:{nbytes}:".encode("utf-8"))
        h.update(lane_sum.view(torch.uint8).cpu().numpy())
        h.update(lane_xor.view(torch.uint8).cpu().numpy())
        if tail_bytes.size > 0:
            h.update(tail_bytes)
        return h.hexdigest()
    raw_np = flat_u8.cpu().numpy()
    h = hashlib.sha256()
    h.update(f"{tuple(t.shape)}:{t.dtype}:".encode("utf-8"))
    h.update(raw_np)
    return h.hexdigest()


def sha256_file(path) -> str:
    """Stream one file through SHA-256."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def exact_median_us(values) -> float:
    """Return exact median of numeric timing samples (averaging middle two when even)."""
    ordered = sorted(float(v) for v in (values or ()))
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def alloc_clean_l2_flush(flush_bytes: int, device: str = "cuda", torch_mod=None):
    """Allocate a non-zero read-only L2 eviction buffer and scalar reduction sink.

    Initialized once outside the timed window so streaming read reduction evicts L2/LLC
    with zero dirty cache-line write-backs into the subsequent timed kernel.
    """
    torch = torch_mod if torch_mod is not None else _try_import_torch()
    if torch is None:
        raise RuntimeError("PyTorch is required for alloc_clean_l2_flush")
    elems = max(int(flush_bytes) // 4, 1)
    buf = torch.ones(elems, dtype=torch.float32, device=device)
    sink = torch.empty((), dtype=torch.float32, device=device)
    return buf, sink


def flush_l2_readonly(flush_buf, sink, torch_mod=None) -> None:
    """Evict L2 / Infinity Cache via read-only streaming reduction (zero dirty lines)."""
    torch = torch_mod if torch_mod is not None else _try_import_torch()
    if torch is None:
        return
    torch.sum(flush_buf, dim=0, out=sink)


def queue_stream_busy_guard(cycles: int = 200_000, torch_mod=None) -> None:
    """Keep the device stream occupied ahead of e0 in warm mode without memory traffic,
    preventing multi-kernel host launch bubbles from leaking into e0..e1.
    """
    torch = torch_mod if torch_mod is not None else _try_import_torch()
    if torch is not None and hasattr(torch, "cuda") and hasattr(torch.cuda, "_sleep"):
        torch.cuda._sleep(int(cycles))


def preload_gpu_steady(
    flush_buf,
    sink,
    *,
    duration_sec: float = DEFAULT_GPU_PRELOAD_SECONDS,
    rewarm_fn=None,
    sync_fn=None,
    torch_mod=None,
) -> None:
    """Drive the GPU under steady load for ``duration_sec`` (default 200ms) before sampling
    so unlocked GPUs climb out of idle power states equally for control and candidate.
    """
    import time as _time

    torch = torch_mod if torch_mod is not None else _try_import_torch()
    sync = sync_fn or (torch.cuda.synchronize if (torch is not None and hasattr(torch, "cuda")) else (lambda: None))
    if duration_sec > 0 and flush_buf is not None and sink is not None:
        end = _time.perf_counter() + float(duration_sec)
        while _time.perf_counter() < end:
            for _ in range(8):
                flush_l2_readonly(flush_buf, sink, torch_mod=torch)
            sync()
    if callable(rewarm_fn):
        rewarm_fn()
        sync()


def measure_synchronized_wall_us(
    run_once_fn,
    *,
    cold: bool,
    flush_buf=None,
    sink=None,
    reps: int = 5,
    est_gpu_us: float = 0.0,
    prepare_fn=None,
    sync_fn=None,
    torch_mod=None,
) -> float:
    """Measure true end-to-end synchronized single-call host+device wall latency in microseconds.

    Unlike summing ``gpu_event_us + async_dispatch_us`` (which double-counts overlapped CPU
    work and misses hidden host synchronization), each repetition flushes/prepares outside the
    window, synchronizes, times ``run_once_fn() + synchronize()`` on ``perf_counter``, and takes
    the exact median.
    """
    import time as _time

    torch = torch_mod if torch_mod is not None else _try_import_torch()
    sync = sync_fn or (torch.cuda.synchronize if (torch is not None and hasattr(torch, "cuda")) else (lambda: None))
    eff_reps = max(1, min(int(reps), 5))
    if est_gpu_us >= 50_000.0:
        eff_reps = min(eff_reps, 2)
    elif est_gpu_us >= 10_000.0:
        eff_reps = min(eff_reps, 3)
    wall_samples = []
    for idx in range(eff_reps):
        if callable(prepare_fn):
            prepare_fn(idx)
        if cold and flush_buf is not None and sink is not None:
            flush_l2_readonly(flush_buf, sink, torch_mod=torch)
        sync()
        t0 = _time.perf_counter()
        run_once_fn()
        sync()
        t1 = _time.perf_counter()
        wall_samples.append((t1 - t0) * 1e6)
    return exact_median_us(wall_samples)
