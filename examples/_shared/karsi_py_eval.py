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
