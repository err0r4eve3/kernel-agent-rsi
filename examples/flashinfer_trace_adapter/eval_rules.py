"""Deterministic seed offsets, corner bucket layouts, conservation checks, and
fp32/algebraic reference helpers for external Python adapters (kernel-agent-rsi).

Kept importable without a GPU or PyTorch so unit tests can audit seed collision freedom,
bucket distributions, and routing conservation on any host.
"""
import hashlib
import os
import random
import re
import sys

_SHARED_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_shared"))
if _SHARED_DIR not in sys.path:
    sys.path.insert(0, _SHARED_DIR)

from karsi_py_eval import (  # noqa: E402
    _try_import_torch,
    DEFAULT_CONFIRM_SEED_OFFSET,
    DEFAULT_QUERY_B_SEED_OFFSET,
    DEFAULT_REPLAY_SEED_OFFSET,
    DEFAULT_WARMUP_SEED_OFFSET,
    buffer_storage_spans,
    build_extreme_ragged_seqlens,
    build_skewed_sparse_indices,
    build_zipfian_gating_logits,
    build_zipfian_topk_ids,
    capture_torch_subkernel_hotspots,
    check_graph_capture,
    check_output_layouts,
    check_raw_outputs_integrity,
    check_reference_locked_dtype,
    check_storage_disjoint,
    classify_oom_exception,
    confirm_seed_offset,
    derive_case_seeds,
    detect_overlapping_output_indices,
    evaluate_skew_degradation,
    export_lowered_ir_artifacts,
    extract_triton_compile_metadata,
    fast_native_signature,
    format_subkernel_hotspots,
    is_oom_exception,
    power_of_two_fullscale_divisor,
    query_b_seed_offset,
    replay_seed_offset,
    resolve_reference_tolerance,
    sample_zipfian_probabilities,
    summarize_routing_skew,
    warmup_seed_offset,
)

_ATOMIC_RE = re.compile(
    r"\b(?:tl\.atomic_(?:add|max|min|cas|xchg|and|or|xor)|atomicAdd|atomicMax|atomicMin|atomicCAS|atomicExch)\b"
)


def build_corner_bucket_counts(num_buckets: int, total_budget: int, block_m: int = 64, seed: int = 20260101) -> list:
    """Build a deterministic bucket-count vector of length ``num_buckets`` within ``total_budget``
    that always exercises sparse/routed boundary bugs (arXiv:2612.16993 b5-b7):

    * final bucket is strictly non-empty (``counts[-1] >= 1``);
    * when ``num_buckets >= 3`` and ``total_budget >= 2``, at least one empty bucket (``0``)
      and at least one single-row bucket (``1``) coexist;
    * includes ``eff_block - 1``, ``eff_block``, and ``eff_block + 1`` non-divisible tail blocks
      whenever ``num_buckets >= 5`` and ``total_budget`` allows.
    """
    if num_buckets <= 0:
        raise ValueError(f"num_buckets must be > 0, got {num_buckets}")
    if total_budget <= 0:
        raise ValueError(f"total_budget must be > 0, got {total_budget}")
    if num_buckets == 1:
        tgt = block_m + 1 if total_budget >= block_m + 1 else total_budget
        return [max(1, tgt)]

    rng = random.Random(int(seed) ^ (num_buckets * 2654435761))
    # Scale effective tile size if the pool budget cannot hold 3 full tiles + sentinel rows.
    eff_block = max(2, int(block_m))
    if num_buckets >= 5 and total_budget < 3 * eff_block + 2:
        eff_block = max(2, (total_budget - 2) // 3)

    counts = [0] * num_buckets
    rem = total_budget

    # 1. Final bucket MUST be a non-empty 1-row sentinel (`counts[-1] == 1`) so an off-by-one shift
    #    at the last bucket boundary (b5) or omitted final bucket (b7) collapses 100% of that bucket's
    #    output even on per-bucket reduction operators (such as Paged MLA / segmented CSR reductions),
    #    while simultaneously satisfying the single-row bucket requirement.
    counts[-1] = 1
    rem -= 1

    interior = list(range(num_buckets - 1))
    rng.shuffle(interior)
    cursor = 0

    # 2. Reserve one explicit empty bucket (0) and another single-row bucket (1) when budget permits.
    if cursor < len(interior):
        counts[interior[cursor]] = 0
        cursor += 1
    if num_buckets >= 6 and cursor < len(interior) and rem >= 3 * eff_block + 1:
        counts[interior[cursor]] = 1
        rem -= 1
        cursor += 1

    # 3. Inject eff_block - 1, eff_block, and eff_block + 1 non-divisible / exact tile boundaries.
    for m in (eff_block - 1, eff_block, eff_block + 1):
        if cursor < len(interior) and rem >= m and m > 0:
            counts[interior[cursor]] = m
            rem -= m
            cursor += 1

    # 4. Distribute a deterministic skewed tail across remaining interior slots within budget.
    while cursor < len(interior) and rem > 0:
        idx = interior[cursor]
        cursor += 1
        cap = min(rem, max(1, eff_block + (rng.randint(0, eff_block))))
        take = rng.randint(0, cap)
        counts[idx] = take
        rem -= take

    return counts


def counts_to_offsets(counts: list) -> list:
    offsets = [0]
    acc = 0
    for c in counts:
        if c < 0:
            raise ValueError(f"negative bucket count {c}")
        acc += int(c)
        offsets.append(acc)
    return offsets


def verify_bucket_conservation(offsets: list, expected_counts: list, total_rows=None):
    """Token-reservation and CSR conservation check (arXiv:2612.16993 Lemma 6 / §3.2).

    Returns ``None`` when valid, or an explanatory error string when violated.
    """
    if len(offsets) != len(expected_counts) + 1:
        return f"bucket_conservation: len(offsets)={len(offsets)} != len(counts)+1={len(expected_counts)+1}"
    if offsets[0] != 0:
        return f"bucket_conservation: offsets[0]={offsets[0]} != 0"
    want_total = sum(int(c) for c in expected_counts) if total_rows is None else int(total_rows)
    for e, want_c in enumerate(expected_counts):
        lo, hi = int(offsets[e]), int(offsets[e + 1])
        if hi < lo:
            return f"bucket_conservation: non-monotone offsets[{e}..{e+1}] = [{lo}, {hi}]"
        if hi - lo != int(want_c):
            return f"bucket_conservation: bucket {e} width {hi - lo} != routed count {int(want_c)} (offsets[{e}..{e+1}]=[{lo},{hi}])"
    if int(offsets[-1]) != want_total:
        return f"bucket_conservation: final offset {offsets[-1]} != total_rows {want_total}"
    return None


def uses_nondeterministic_atomics(source_text: str) -> bool:
    """Return True if candidate source (ignoring single-line comments) uses atomic RMW ops."""
    if not source_text:
        return False
    cleaned = []
    for line in source_text.splitlines():
        no_py = line.split("#", 1)[0]
        # Avoid stripping Python floor-div `//` when line has no C block/semicolon cues.
        if "//" in no_py and (";" in no_py or "{" in no_py or "}" in no_py or no_py.lstrip().startswith("//")):
            no_py = no_py.split("//", 1)[0]
        cleaned.append(no_py)
    return bool(_ATOMIC_RE.search("\n".join(cleaned)))


def resolve_candidate_allow_atomic(
    source_path: str | None,
    fallback_source: str | None = None,
    probes_enabled: bool = True,
) -> bool:
    """Resolve atomic determinism tolerance for both resident requests (source_path) and CLI subcommands (ARGS.source)."""
    if not probes_enabled:
        return False
    eff_path = source_path or fallback_source
    if not eff_path or not os.path.exists(eff_path):
        return False
    try:
        with open(eff_path, encoding="utf-8", errors="ignore") as sf:
            return uses_nondeterministic_atomics(sf.read())
    except Exception:
        return False


def check_double_run_determinism(outs_1, outs_2, allow_atomic_tol: bool = False, atol: float = 0.0, rtol: float = 0.0):
    """Verify two back-to-back calls on identical inputs agree bitwise (or within atol/rtol for atomics).

    Returns ``None`` when consistent, or an explanatory error string when nondeterminism is detected.
    """
    import torch

    if len(outs_1) != len(outs_2):
        return f"determinism: output count {len(outs_1)} != {len(outs_2)}"
    for i, (a, b) in enumerate(zip(outs_1, outs_2)):
        if a.shape != b.shape:
            return f"determinism: out[{i}] shape {tuple(a.shape)} != {tuple(b.shape)}"
        if a.dtype != b.dtype:
            return f"determinism: out[{i}] dtype {a.dtype} != {b.dtype}"
        if a.numel() == 0:
            continue
        if not allow_atomic_tol or not a.is_floating_point():
            ba = a.detach().contiguous().reshape(-1).view(torch.uint8)
            bb = b.detach().contiguous().reshape(-1).view(torch.uint8)
            diff = ba != bb
            if bool(diff.any().item()):
                n_bad = int(diff.sum().item())
                return f"determinism: out[{i}] bitwise mismatch across identical-input double run ({n_bad} bytes differ)"
        else:
            fa = a.detach().float()
            fb = b.detach().float()
            nan_mismatch = torch.isnan(fa) != torch.isnan(fb)
            inf_mismatch = (torch.isinf(fa) != torch.isinf(fb)) | (
                torch.isinf(fa) & torch.isinf(fb) & (torch.sign(fa) != torch.sign(fb))
            )
            if bool((nan_mismatch | inf_mismatch).any().item()):
                return f"determinism: out[{i}] NaN/Inf pattern mismatch across atomic double run"
            both_fin = torch.isfinite(fa) & torch.isfinite(fb)
            if bool(both_fin.any().item()):
                adiff = (fa[both_fin] - fb[both_fin]).abs()
                tol = float(atol) + float(rtol) * fb[both_fin].abs()
                if bool((adiff > tol).any().item()):
                    mx = float(adiff.max().item())
                    return f"determinism: out[{i}] atomic double-run max_abs_diff={mx:.4g} exceeds atol={atol} rtol={rtol}"
    return None


def build_high_logit_override(inputs: dict, fresh=None):
    """Build a high-magnitude logit override to catch unsafe exp(logit) overflow (TensorLean class).

    Targets attention (query + scale or query + kv) and direct logit/gating tensors; returns None
    for operators without softmax/logit dynamic range.
    """
    import torch

    # Pattern A: query tensor(s) + explicit softmax scale scalar.
    scale_key = next(
        (s for s in ("sm_scale", "scale", "softmax_scale") if isinstance(inputs.get(s), (int, float))),
        None,
    )
    q_keys = [
        k for k, v in inputs.items()
        if k.lower().startswith("q") and torch.is_tensor(v) and v.is_floating_point()
    ]
    if scale_key is not None and q_keys:
        ov = {k: (inputs[k].float() * 4.0).to(inputs[k].dtype) for k in q_keys}
        ov[scale_key] = float(inputs[scale_key]) * 12.0
        return ov

    # Pattern B: attention query `q` + `kv*`/`key*` tensor without explicit scale scalar.
    if (
        "q" in inputs
        and torch.is_tensor(inputs["q"])
        and inputs["q"].is_floating_point()
        and any(
            ("kv" in k.lower() or "key" in k.lower()) and torch.is_tensor(v) and v.is_floating_point()
            for k, v in inputs.items()
            if k != "q"
        )
    ):
        return {"q": (inputs["q"].float() * 24.0).to(inputs["q"].dtype)}

    # Pattern C: direct logit / gating tensor.
    # Shift each row so its maximum crosses the fp32 exp() overflow threshold (88.72) while
    # preserving relative gaps in [-20, 0] to avoid artificial topk/softmax saturation ties.
    for key in ("gating_output", "logits", "scores", "attn_logits"):
        t = inputs.get(key)
        if torch.is_tensor(t) and t.is_floating_point() and t.dim() >= 1 and t.shape[-1] >= 2:
            xf = t.detach().float()
            x_shift = (xf - xf.amax(dim=-1, keepdim=True)) * 2.0 + 100.0
            return {key: x_shift.to(t.dtype)}
    return None


def build_masked_neginf_override(inputs: dict):
    """Set leading columns of row 0 in direct logit/gating tensors to -inf (TensorLean Liger #1660).

    Leaves the trailing half of the row finite so reference softmax/topk remain well-defined.
    """
    import torch

    for key in ("gating_output", "logits", "scores", "attn_bias"):
        t = inputs.get(key)
        if torch.is_tensor(t) and t.is_floating_point() and t.dim() >= 2 and t.shape[-1] >= 8:
            x = t.detach().clone()
            k = min(64, x.shape[-1] // 2)
            x[..., 0, :k] = -float("inf")
            return {key: x}
    return None


def build_masked_kv_nan_hole_override(inputs: dict):
    """Poison unreferenced / -inf-masked KV-cache hole slots with NaN (-kvu slot-recycling class).

    Catches FP16/BF16/FP32 attention kernels (especially Tensor/Matrix Core P @ V paths and
    branchless -1 -> 0 index clamps) that set masked score = -inf (P = 0.0) without skipping
    or zeroing/sanitizing masked V lanes, triggering IEEE-754 ``0.0 * NaN = NaN``.
    """
    import torch

    # Pattern A: Sparse indexed KV cache (e.g. DSA sparse_indices + ckv_cache / kv_cache / k_cache / v_cache).
    sp = inputs.get("sparse_indices")
    if (
        torch.is_tensor(sp)
        and sp.dtype in (torch.int32, torch.int64)
        and sp.dim() == 2
        and sp.shape[0] >= 1
        and sp.shape[1] >= 2
    ):
        cache_items = [
            (k, v)
            for k, v in inputs.items()
            if torch.is_tensor(v) and v.is_floating_point() and v.dim() >= 2 and "cache" in k.lower()
        ]
        if cache_items:
            c0 = cache_items[0][1]
            # Support both paged [num_pages, page_size, ...] and flat [num_slots, ...] KV caches.
            max_sp = int(sp.max().item()) if sp.numel() > 0 else 0
            is_paged = c0.dim() >= 3 and (max_sp >= int(c0.shape[0]) or int(c0.shape[0]) * int(c0.shape[1]) > max_sp)
            total_slots = int(c0.shape[0]) * int(c0.shape[1]) if is_paged else int(c0.shape[0])
            if total_slots >= 2:
                sp_mod = sp.detach().clone()
                sp_mod = torch.where(sp_mod == 0, torch.ones_like(sp_mod), sp_mod)
                sp_mod[:, -1] = -1
                ov = {"sparse_indices": sp_mod}
                for ck, cv in cache_items:
                    c_clone = cv.detach().clone()
                    if c_clone.dim() >= 3 and is_paged:
                        c_clone[0, 0] = float("nan")
                    else:
                        c_clone[0] = float("nan")
                    ov[ck] = c_clone
                return ov

    # Pattern B: Paged CSR KV cache (indptr/offsets + indices + *_cache).
    p_name, i_name = find_csr_pair(inputs)
    if p_name and i_name:
        indptr = inputs[p_name]
        indices = inputs[i_name]
        cache_items = [
            (k, v)
            for k, v in inputs.items()
            if torch.is_tensor(v)
            and v.is_floating_point()
            and v.dim() >= 2
            and "cache" in k.lower()
            and int(v.shape[0]) >= 2
        ]
        total = int(indptr[-1].item())
        if cache_items and 1 <= total <= int(indices.numel()):
            num_pages = min(int(v.shape[0]) for _, v in cache_items)
            if num_pages >= 2:
                idx_mod = indices.detach().clone()
                active = idx_mod[:total]
                idx_mod[:total] = torch.where(active == 0, torch.ones_like(active), active)
                ov = {i_name: idx_mod}
                for ck, cv in cache_items:
                    c_clone = cv.detach().clone()
                    c_clone[0] = float("nan")
                    ov[ck] = c_clone
                return ov

    # Pattern C: Explicit additive attention mask/bias + dense K/V tensors.
    for mkey in ("attn_mask", "attn_bias", "mask"):
        mt = inputs.get(mkey)
        if not (torch.is_tensor(mt) and mt.is_floating_point() and mt.dim() >= 2 and int(mt.shape[-1]) >= 2):
            continue
        seq_kv = int(mt.shape[-1])
        kv_matches = []
        for kname in ("v", "value", "k", "key", "kv"):
            kt = inputs.get(kname)
            if torch.is_tensor(kt) and kt.is_floating_point() and kt.dim() >= 2:
                for ax in range(kt.dim() - 1):
                    if int(kt.shape[ax]) == seq_kv:
                        kv_matches.append((kname, kt, ax))
                        break
        if any(kn in ("v", "value", "kv") for kn, _, _ in kv_matches):
            m_clone = mt.detach().clone()
            m_clone[..., -1] = -float("inf")
            ov = {mkey: m_clone}
            for kn, kt, ax in kv_matches:
                k_clone = kt.detach().clone()
                sl = [slice(None)] * k_clone.dim()
                sl[ax] = -1
                k_clone[tuple(sl)] = float("nan")
                ov[kn] = k_clone
            return ov

    return None


def build_strided_view_override(
    inputs: dict,
    max_numel: int = 4_194_304,
    pad_cols: int = 16,
    storage_offset_elems: int = 1,
):
    """Wrap eligible 2D+ float inputs in non-contiguous, non-16B-aligned views padded with NaN canaries.

    Returns ``(overrides_dict, canaries_list)``. Unmasked tail reads ingest NaN; OOB writes corrupt
    the canary guard zones checked by ``verify_strided_canaries``.
    """
    import torch

    overrides = {}
    canaries = []
    for k, t in inputs.items():
        if not (torch.is_tensor(t) and t.is_floating_point() and t.dim() >= 2):
            continue
        D = int(t.shape[-1])
        if D < 2 or t.numel() == 0 or t.numel() > max_numel:
            continue
        outer = int(t.numel()) // D
        D_pad = D + int(pad_cols)
        off = int(storage_offset_elems)
        raw = torch.full((off + outer * D_pad + int(pad_cols),), float("nan"), dtype=t.dtype, device=t.device)
        body = raw[off : off + outer * D_pad].view(outer, D_pad)
        sub = body[:, :D]
        sub.copy_(t.reshape(outer, D))
        view = sub.view(t.shape)
        if view.is_contiguous():
            continue
        overrides[k] = view
        canaries.append((k, raw, off, outer * D_pad, body, D))
    return overrides, canaries


def verify_strided_canaries(canaries: list):
    """Check that NaN sentinel guard zones around strided input views were not overwritten."""
    import torch

    for k, raw, off, body_len, body, D in canaries:
        if off > 0 and not bool(torch.isnan(raw[:off]).all().item()):
            return f"strided_canary: leading guard before input '{k}' was overwritten"
        tail = raw[off + body_len :]
        if tail.numel() > 0 and not bool(torch.isnan(tail).all().item()):
            return f"strided_canary: trailing guard after input '{k}' was overwritten"
        if not bool(torch.isnan(body[:, D:]).all().item()):
            return f"strided_canary: row-padding guard inside input '{k}' was overwritten"
    return None


def alloc_canary_tensor(shape, dtype, device="cpu", pad_elems: int = 64):
    """Allocate an output tensor surrounded by pre/post sentinel guard zones."""
    import torch

    total_inner = 1
    for s in shape:
        total_inner *= int(s)
    pad = max(1, int(pad_elems))
    sentinel = float("nan") if dtype.is_floating_point else -12345
    raw = torch.full((pad + total_inner + pad,), sentinel, dtype=dtype, device=device)
    view = raw[pad : pad + total_inner].view(shape)
    return view, (raw, pad, total_inner, sentinel)


def verify_canary_tensor(record):
    """Verify pre/post sentinel guard zones around an output canary tensor are untouched."""
    import torch

    raw, pad, total_inner, sentinel = record
    pre = raw[:pad]
    post = raw[pad + total_inner :]
    if raw.dtype.is_floating_point:
        ok_pre = bool(torch.isnan(pre).all().item())
        ok_post = bool(torch.isnan(post).all().item())
    else:
        ok_pre = bool((pre == sentinel).all().item())
        ok_post = bool((post == sentinel).all().item())
    if not ok_pre:
        return "output_canary: leading guard zone overwritten (OOB underflow write)"
    if not ok_post:
        return "output_canary: trailing guard zone overwritten (OOB overflow write)"
    return None


# --- MAGOS-inspired Stateful / Paged-KV History Canaries, Restored Replay & Continuous Steps ---

def _is_tensor(x) -> bool:
    torch = _try_import_torch()
    return bool(torch is not None and torch.is_tensor(x))


def _flatten_floats(x) -> list:
    if isinstance(x, (list, tuple)):
        out = []
        for item in x:
            out.extend(_flatten_floats(item))
        return out
    return [float(x)]


DEFAULT_CONTINUOUS_STEPS = 4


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
        mixed = body_i64 * (row_idx * 2685821657736338717 + 1)
        lane_sum = mixed.sum(dim=0)
        lane_xor = (body_i64 ^ (row_idx * (-7046029254386353131))).sum(dim=0)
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


def snapshot_readonly_history(inputs: dict, writable_keys=(), active_page_slots=None) -> dict:
    """Snapshot full-buffer SHA-256 digests of read-only inputs and inactive Paged-KV/state regions."""
    writable = set(writable_keys or ())
    slots = active_page_slots or {}
    snap = {}
    for k, v in inputs.items():
        if k in writable:
            continue
        if _is_tensor(v) or isinstance(v, (list, tuple, bytes, bytearray, memoryview)):
            snap[k] = bitwise_tensor_digest(v, exclude_first_dim_indices=slots.get(k))
    return snap


def verify_readonly_history_intact(inputs: dict, snapshot: dict, active_page_slots=None):
    """Verify no byte in any read-only input or inactive historical KV page was mutated."""
    slots = active_page_slots or {}
    mutated = []
    for k, want_digest in snapshot.items():
        if k not in inputs:
            mutated.append(f"{k}(missing)")
            continue
        got_digest = bitwise_tensor_digest(inputs[k], exclude_first_dim_indices=slots.get(k))
        if got_digest != want_digest:
            mutated.append(k)
    if mutated:
        return f"history_canary: candidate mutated read-only input or historical KV page(s): {mutated}"
    return None


def _clone_state_item(x):
    if _is_tensor(x):
        return x.detach().clone()
    if isinstance(x, bytearray):
        return bytearray(x)
    if isinstance(x, list):
        return [_clone_state_item(v) for v in x]
    return x


def _seq_determinism_check(outs_1, outs_2, allow_atomic_tol: bool = False, atol: float = 0.0, rtol: float = 0.0):
    if len(outs_1) != len(outs_2):
        return f"determinism: output count {len(outs_1)} != {len(outs_2)}"
    if outs_1 and _is_tensor(outs_1[0]):
        return check_double_run_determinism(outs_1, outs_2, allow_atomic_tol=allow_atomic_tol, atol=atol, rtol=rtol)
    for i, (a, b) in enumerate(zip(outs_1, outs_2)):
        if not allow_atomic_tol:
            if bitwise_tensor_digest(a) != bitwise_tensor_digest(b):
                return f"determinism: out[{i}] bitwise digest mismatch across identical-input double run"
        else:
            fa = _flatten_floats(a)
            fb = _flatten_floats(b)
            if len(fa) != len(fb):
                return f"determinism: out[{i}] length {len(fa)} != {len(fb)}"
            for x, y in zip(fa, fb):
                if abs(x - y) > float(atol) + float(rtol) * abs(y):
                    return f"determinism: out[{i}] diff {abs(x - y):.4g} exceeds atol={atol} rtol={rtol}"
    return None


def verify_restored_replay_idempotence(
    run_once_fn,
    restore_state_fn,
    state_tensors_fn=None,
    allow_atomic_tol: bool = False,
    atol: float = 0.0,
    rtol: float = 0.0,
):
    """Verify untimed state-restoration + double replay produces identical outputs and updated states."""
    restore_state_fn()
    outs_1 = [_clone_state_item(o) for o in run_once_fn()]
    state_1 = [_clone_state_item(t) for t in (state_tensors_fn() if state_tensors_fn else ())]

    restore_state_fn()
    outs_2 = [_clone_state_item(o) for o in run_once_fn()]
    state_2 = [_clone_state_item(t) for t in (state_tensors_fn() if state_tensors_fn else ())]

    out_err = _seq_determinism_check(outs_1, outs_2, allow_atomic_tol=allow_atomic_tol, atol=atol, rtol=rtol)
    if out_err:
        return f"restored_replay_exact: output diverged after untimed state restore ({out_err})"
    if state_1:
        st_err = _seq_determinism_check(state_1, state_2, allow_atomic_tol=allow_atomic_tol, atol=atol, rtol=rtol)
        if st_err:
            return f"restored_replay_exact: updated state diverged after untimed state restore ({st_err})"
    return None


def verify_continuous_autoregressive_steps(
    cand_step_fn,
    ref_step_fn,
    init_cand_state,
    init_ref_state,
    steps: int = DEFAULT_CONTINUOUS_STEPS,
    atol: float = 1e-2,
    rtol: float = 1e-2,
):
    """Run ``steps`` consecutive stateful steps where candidate and reference evolve their own states
    WITHOUT intermediate state resynchronization (MAGOS ``continuous_checks``)."""
    import math

    torch = _try_import_torch()
    if steps <= 0:
        return 0, None
    c_state = init_cand_state
    r_state = init_ref_state
    shared_tok = None
    for step_idx in range(int(steps)):
        r_outs, r_state, next_tok = ref_step_fn(step_idx, r_state, shared_tok)
        c_outs, c_state, _ = cand_step_fn(step_idx, c_state, shared_tok)
        if len(c_outs) != len(r_outs):
            return step_idx + 1, (
                f"continuous_steps[step={step_idx}]: output count {len(c_outs)} != {len(r_outs)}"
            )
        for oi, (got, want) in enumerate(zip(c_outs, r_outs)):
            if torch is not None and torch.is_tensor(got) and torch.is_tensor(want):
                gf = got.detach().float().cpu()
                wf = want.detach().float().cpu()
                if gf.shape != wf.shape:
                    return step_idx + 1, (
                        f"continuous_steps[step={step_idx},out={oi}]: shape {tuple(gf.shape)} != {tuple(wf.shape)}"
                    )
                nan_bad = torch.isnan(gf) != torch.isnan(wf)
                both_inf = torch.isinf(gf) & torch.isinf(wf) & (torch.sign(gf) == torch.sign(wf))
                inf_bad = (torch.isinf(gf) != torch.isinf(wf)) | (torch.isinf(gf) & torch.isinf(wf) & (torch.sign(gf) != torch.sign(wf)))
                diff = (gf - wf).abs()
                diff[both_inf] = 0.0
                bad = (diff > float(atol) + float(rtol) * wf.abs()) | nan_bad | inf_bad
                bad[both_inf] = False
                if bool(bad.any().item()):
                    finite = diff[torch.isfinite(diff)]
                    if finite.numel():
                        mx = float(finite.max().item())
                    elif bool(inf_bad[bad].any().item()):
                        mx = float("inf")
                    else:
                        mx = float("nan")
                    return step_idx + 1, (
                        f"continuous_steps[step={step_idx},out={oi}]: unsynchronized state drift exceeded "
                        f"atol={atol} rtol={rtol} (max_abs_err={mx:.4g})"
                    )
            else:
                gf = _flatten_floats(got)
                wf = _flatten_floats(want)
                if len(gf) != len(wf):
                    return step_idx + 1, (
                        f"continuous_steps[step={step_idx},out={oi}]: len {len(gf)} != {len(wf)}"
                    )
                mx = 0.0
                failed = False
                for gv, wv in zip(gf, wf):
                    if math.isnan(gv) != math.isnan(wv):
                        failed = True
                        mx = float("nan")
                        break
                    if math.isnan(gv) and math.isnan(wv):
                        continue
                    if math.isinf(gv) and math.isinf(wv) and ((gv > 0) == (wv > 0)):
                        continue
                    if math.isinf(gv) or math.isinf(wv):
                        failed = True
                        mx = float("inf")
                        break
                    d = abs(gv - wv)
                    if d > mx:
                        mx = d
                    if d > float(atol) + float(rtol) * abs(wv):
                        failed = True
                if failed:
                    return step_idx + 1, (
                        f"continuous_steps[step={step_idx},out={oi}]: unsynchronized state drift exceeded "
                        f"atol={atol} rtol={rtol} (max_abs_err={mx:.4g})"
                    )
        shared_tok = next_tok
    return int(steps), None


def verify_topk_index_set_parity(got, want, max_row_swaps: int = 16) -> bool:
    """Return True iff every row mismatch between 2D top-K index outputs ``got`` and ``want``
    is a sparse (<= ``max_row_swaps``) duplicate-free permutation of the exact same selected
    top-K token set with identical ``-1`` padding positions (canonicalizing unstable GPU
    ``aten::topk`` 8-lane BitonicSort order flips on bit-identical IEEE-754 reference ties
    such as ``0x4085a94c == 0x4085a94c`` while rejecting any cross-boundary token change,
    duplicate index, padding mismatch, or bulk scramble).
    """
    torch = _try_import_torch()
    if torch is not None and torch.is_tensor(got) and torch.is_tensor(want):
        if got.ndim != 2 or want.ndim != 2 or got.shape != want.shape:
            return False
        g_cpu = got.detach().cpu()
        w_cpu = want.detach().cpu()
        row_diffs = (g_cpu != w_cpu).sum(dim=-1)
        bad_rows = torch.nonzero(row_diffs > 0).flatten()
        if bad_rows.numel() == 0:
            return True
        if bool((row_diffs[bad_rows] > int(max_row_swaps)).any().item()):
            return False
        g_rows = g_cpu[bad_rows].tolist()
        w_rows = w_cpu[bad_rows].tolist()
    elif isinstance(got, (list, tuple)) and isinstance(want, (list, tuple)):
        if len(got) != len(want) or not got:
            return False
        g_rows, w_rows = [], []
        for gr, wr in zip(got, want):
            if not isinstance(gr, (list, tuple)) or not isinstance(wr, (list, tuple)) or len(gr) != len(wr):
                return False
            swaps = sum(1 for a, b in zip(gr, wr) if a != b)
            if swaps > int(max_row_swaps):
                return False
            if swaps > 0:
                g_rows.append(list(gr))
                w_rows.append(list(wr))
        if not g_rows:
            return True
    else:
        return False

    for gr, wr in zip(g_rows, w_rows):
        if [x == -1 for x in gr] != [x == -1 for x in wr]:
            return False
        g_valid = [x for x in gr if x != -1]
        w_valid = [x for x in wr if x != -1]
        if len(set(g_valid)) != len(g_valid) or len(set(w_valid)) != len(w_valid):
            return False
        if set(g_valid) != set(w_valid):
            return False
    return True


def rewrite_reference_to_fp32(src: str) -> str:
    """Rewrite 16-bit output casts in a definition reference (including ``y.to(hidden_states.dtype)``)
    to ``torch.float32`` so ``control_max_err`` measures genuine baseline 16-bit quantization error
    instead of subtracting two identical 16-bit tensors (``0.0 -> 1e-6``).
    """
    import re

    out = src.replace("torch.bfloat16", "torch.float32").replace("torch.float16", "torch.float32")
    return re.sub(r"\.to\(\s*[A-Za-z_][A-Za-z0-9_]*\.dtype\s*\)", ".to(torch.float32)", out)


def replay_reference_cache_key(reference_src: str, case_id: int, seed: int, replay_offset: int, workload_axes=None) -> str:
    """Compute a deterministic SHA-256 disk-cache key for ``post_bench_replay`` reference outputs.

    Binds the exact definition reference source text, 1-based case ID, base seed, replay seed offset,
    and optional resolved workload axes so isolated confirmation subprocesses safely reuse identical
    read-only CPU reference outputs without re-executing slow Python reference loops 16 times.
    """
    axes_repr = ""
    if isinstance(workload_axes, dict) and workload_axes:
        axes_repr = "|".join(f"{k}={workload_axes[k]}" for k in sorted(workload_axes))
    payload = f"karsi-replay-ref-v2-chunk32m|case={int(case_id)}|seed={int(seed)}|off={int(replay_offset)}|axes={axes_repr}|ref={reference_src}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_or_cache_fi_replay_outputs(
    op_name: str,
    reference_src: str,
    case_id: int,
    seed: int,
    replay_offset: int,
    workload_axes,
    expected_len: int,
    compute_fn,
    cache_root: str = "",
):
    """Load cached ``post_bench_replay`` CPU reference outputs from disk or compute & save atomically."""
    import os
    import torch

    rkey = replay_reference_cache_key(reference_src, case_id, seed, replay_offset, workload_axes=workload_axes)
    root = cache_root or os.environ.get("KARSI_FI_REPLAY_CACHE_DIR", "") or os.path.join("/tmp", "karsi-fi-replay-ref")
    disk_dir = os.path.join(root, op_name or "fi_op")
    disk_path = os.path.join(disk_dir, f"case_{int(case_id)}_{rkey[:24]}.pt")
    if os.path.exists(disk_path):
        try:
            loaded = torch.load(disk_path, map_location="cpu", weights_only=True)
            if isinstance(loaded, list) and len(loaded) == int(expected_len):
                return loaded, True
        except Exception:
            pass
    ref_outs = compute_fn()
    try:
        os.makedirs(disk_dir, exist_ok=True)
        tmp_p = f"{disk_path}.{os.getpid()}.tmp"
        torch.save(ref_outs, tmp_p)
        os.replace(tmp_p, disk_path)
    except Exception:
        pass
    return ref_outs, False


def find_csr_pair(inputs: dict):
    """Detect a 1-D integer CSR (indptr, indices) pair."""
    import torch

    int_1d = {
        k: v for k, v in inputs.items()
        if torch.is_tensor(v) and v.dtype in (torch.int32, torch.int64) and v.dim() == 1
    }
    for p_name, p_t in int_1d.items():
        if ("indptr" not in p_name and "offsets" not in p_name) or p_t.numel() < 2:
            continue
        if int(p_t[0].item()) != 0:
            continue
        total = int(p_t[-1].item())
        if total < 1:
            continue
        for i_name, i_t in int_1d.items():
            if i_name != p_name and "indices" in i_name and i_t.numel() == total:
                return p_name, i_name
    return None, None


def build_skewed_csr_override(inputs: dict, seed: int = 20261226, hot_share: float = 0.75, include_empty: bool = True):
    """Build an extreme long-short ragged CSR ``(indptr, indices)`` override preserving KV budget."""
    import torch

    p_name, i_name = find_csr_pair(inputs)
    if not p_name:
        return None
    indptr = inputs[p_name]
    indices = inputs[i_name]
    num_buckets = int(indptr.numel()) - 1
    budget = int(indices.numel())
    if num_buckets < 2 or budget < 2:
        return None
    counts = build_extreme_ragged_seqlens(
        num_buckets, budget, seed=seed, include_empty=include_empty, hot_share=hot_share
    )
    offsets = counts_to_offsets(counts)
    cerr = verify_bucket_conservation(offsets, counts)
    if cerr:
        raise ValueError(cerr)
    needed = int(offsets[-1])
    c_indptr = torch.tensor(offsets, dtype=indptr.dtype, device=indptr.device)
    c_indices = indices[:needed].clone()
    return {
        "indptr_name": p_name,
        "indices_name": i_name,
        "overrides": {p_name: c_indptr, i_name: c_indices},
        "offsets": offsets,
        "counts": counts,
    }


def build_skewed_sparse_indices_override(inputs: dict, seed: int = 20261226, alpha: float = 1.3):
    """Build a Zipfian hot-page clustered ``sparse_indices`` override with empty ``-1`` blocks."""
    import torch

    sp = inputs.get("sparse_indices")
    if not (torch.is_tensor(sp) and sp.dim() == 2 and sp.dtype in (torch.int32, torch.int64)):
        return None
    t, topk = int(sp.shape[0]), int(sp.shape[1])
    cache = inputs.get("ckv_cache")
    if torch.is_tensor(cache) and cache.dim() >= 2:
        num_pages, page_size = int(cache.shape[0]), int(cache.shape[1])
    else:
        max_id = int(sp.max().item()) if int(sp.numel()) > 0 else 63
        page_size = 64
        num_pages = max(1, (max_id + page_size) // page_size)
    rows = build_skewed_sparse_indices(
        t,
        topk,
        num_pages,
        page_size=page_size,
        alpha=alpha,
        empty_token_rows=1 if t >= 2 else 0,
        empty_block_prob=0.25,
        block_n=64,
        seed=seed,
    )
    skew_t = torch.tensor(rows, dtype=sp.dtype, device=sp.device)
    return {"sparse_indices": skew_t}


def build_skewed_moe_routing_override(inputs: dict, seed: int = 20261226, alpha: float = 1.3):
    """Build a Zipfian hot/empty-expert ``routing_logits`` (or ``gating_output``) override.

    For EP-sharded MoE definitions (e.g. DeepSeek-V3 ``H=7168, E=256, E_local=32``), pins the
    hottest expert and at least ``max(1, E_local // 4)`` empty experts inside the active rank
    ``[local_expert_offset, local_expert_offset + E_local)`` and zeroes ``routing_bias`` so
    static bias cannot mask the skewed routing distribution.
    """
    import torch

    key = None
    for cand in ("routing_logits", "gating_output"):
        t = inputs.get(cand)
        if torch.is_tensor(t) and t.dim() == 2 and t.is_floating_point() and t.shape[0] >= 1 and t.shape[1] >= 2:
            key = cand
            break
    if key is None:
        return None
    t = inputs[key]
    num_tokens, num_experts = int(t.shape[0]), int(t.shape[1])

    off_raw = inputs.get("local_expert_offset", 0)
    local_offset = int(off_raw) if isinstance(off_raw, int) else 0
    w1 = inputs.get("gemm1_weights")
    if torch.is_tensor(w1) and w1.dim() >= 1:
        num_local = int(w1.shape[0])
    else:
        num_local = min(32, num_experts)

    rows = build_zipfian_gating_logits(
        num_tokens,
        num_experts,
        top_k=min(8, num_experts),
        alpha=alpha,
        seed=seed,
        empty_expert_fraction=0.25,
    )

    if 0 <= local_offset < num_experts and num_local >= 2:
        local_end = min(num_experts, local_offset + num_local)
        span = local_end - local_offset
        if span >= 2:
            col_means = [sum(rows[r][c] for r in range(num_tokens)) / float(num_tokens) for c in range(num_experts)]

            def _swap_cols(c1: int, c2: int) -> None:
                if c1 == c2:
                    return
                for r in range(num_tokens):
                    rows[r][c1], rows[r][c2] = rows[r][c2], rows[r][c1]
                col_means[c1], col_means[c2] = col_means[c2], col_means[c1]

            # Pin hottest expert to local_offset.
            hot_col = max(range(num_experts), key=lambda c: col_means[c])
            _swap_cols(hot_col, local_offset)

            # Pin at least max(1, span // 4) empty (<= -25.0 mean logit) experts into [local_offset + 1, local_end).
            want_empty = min(span - 1, max(1, span // 4))
            local_empty = [c for c in range(local_offset + 1, local_end) if col_means[c] <= -25.0]
            outside_empty = [
                c for c in range(num_experts)
                if (c < local_offset or c >= local_end) and col_means[c] <= -25.0
            ]
            local_nonempty = [c for c in range(local_offset + 1, local_end) if col_means[c] > -25.0]
            while len(local_empty) < want_empty and outside_empty and local_nonempty:
                src_e = outside_empty.pop(0)
                dst_c = local_nonempty.pop(-1)
                _swap_cols(src_e, dst_c)
                local_empty.append(dst_c)

    overrides = {key: torch.tensor(rows, dtype=t.dtype, device=t.device)}
    bias = inputs.get("routing_bias")
    if torch.is_tensor(bias):
        overrides["routing_bias"] = torch.zeros_like(bias)
    return overrides






