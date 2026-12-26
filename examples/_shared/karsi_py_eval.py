"""Shared framework-owned anti-cheat, seed-derivation, layout/dtype contract,
native artifact signature, and 3-side OOM attribution primitives for Python
evaluation adapters (examples/flashinfer_trace_adapter & examples/atrex_triton_adapter).

Pure Python stdlib at import time (PyTorch is imported lazily when available)
so CI can run deterministic anti-cheat contract unit tests without a GPU.
"""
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
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            digest = h.hexdigest()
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

        def timed_run(self, *args, **kwargs):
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
            events.append((str(kname), e0, e1))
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
        for m in dev_spans:
            if not m["is_comm"] or (m["tid"] and m["tid"] == c["tid"]):
                continue
            ov_s = max(c["start"], m["start"])
            ov_e = min(c["end"], m["end"])
            if ov_e > ov_s:
                overlap_us += (ov_e - ov_s)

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
