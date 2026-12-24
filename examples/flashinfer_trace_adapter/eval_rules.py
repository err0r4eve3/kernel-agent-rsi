"""Deterministic seed offsets, corner bucket layouts, conservation checks, and
fp32/algebraic reference helpers for external Python adapters (kernel-agent-rsi).

Kept importable without a GPU or PyTorch so unit tests can audit seed collision freedom,
bucket distributions, and routing conservation on any host.
"""
import hashlib
import os
import random
import re

DEFAULT_QUERY_B_SEED_OFFSET = 7919
DEFAULT_CONFIRM_SEED_OFFSET = 1000003
DEFAULT_REPLAY_SEED_OFFSET = 15485863
DEFAULT_WARMUP_SEED_OFFSET = 31337

_ATOMIC_RE = re.compile(
    r"\b(?:tl\.atomic_(?:add|max|min|cas|xchg|and|or|xor)|atomicAdd|atomicMax|atomicMin|atomicCAS|atomicExch)\b"
)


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


def seed_input_digest(seed: int, case_id: int, slot: str) -> str:
    h = hashlib.sha256(f"{seed}:{case_id}:{slot}".encode()).hexdigest()
    return h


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

def _try_import_torch():
    try:
        import torch

        return torch
    except ImportError:
        return None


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
                nan_bad = torch.isnan(gf) & ~torch.isnan(wf)
                both_inf = torch.isinf(gf) & torch.isinf(wf) & (torch.sign(gf) == torch.sign(wf))
                diff = (gf - wf).abs()
                diff[both_inf] = 0.0
                bad = (diff > float(atol) + float(rtol) * wf.abs()) | nan_bad
                bad[both_inf] = False
                if bool(bad.any().item()):
                    finite = diff[torch.isfinite(diff)]
                    mx = float(finite.max().item()) if finite.numel() else float("nan")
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
                    if math.isnan(gv) and not math.isnan(wv):
                        failed = True
                        mx = float("nan")
                        break
                    if math.isinf(gv) and math.isinf(wv) and ((gv > 0) == (wv > 0)):
                        continue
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


# ---------------------------------------------------------------------------
# SWE-kernel-bench-harness anti-cheat & 3-side OOM attribution rules
# (arXiv:2612.21630 §5.2, bench_utils.py, output_layout.py, driver_utils.py)
# ---------------------------------------------------------------------------

_SPARSE_ATTRS = {
    "coo": ("data", "row", "col"),
    "csr": ("data", "indices", "indptr"),
    "csc": ("data", "indices", "indptr"),
    "bsr": ("data", "indices", "indptr"),
    "dia": ("data", "offsets"),
}


def buffer_storage_spans(value) -> list:
    """Return ``[(start_addr, end_addr), ...]`` underlying backing buffer ranges for ``value``.

    Checks ``untyped_storage()`` on PyTorch tensors (so offset slices/views of the same storage
    are caught even when ``tensor.data_ptr()`` differs), root ``.base`` for NumPy/CuPy arrays via
    ``__cuda_array_interface__`` / ``__array_interface__``, and CSR/COO component arrays.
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
        if hasattr(value, "untyped_storage"):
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


def check_storage_disjoint(candidate_out, forbidden_buffers, label: str = "output"):
    """Verify no buffer behind ``candidate_out`` overlaps any storage span in ``forbidden_buffers``.

    Prevents zero-compute view/slice aliasing of read-only inputs or reference outputs.
    Returns ``None`` if disjoint, or a ``storage_overlap: ...`` error message.
    """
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
    """Validate declared ``output_layouts`` on raw candidate outputs BEFORE ``.clone()`` or ``.float()``.

    ``requirements`` is a sequence of dicts ``{"output_index": int, "layout": "contiguous"|"column_major"}``
    (or strings ``"contiguous"`` / ``"column_major"`` applied positionally).
    ``column_major`` enforces vLLM's 2D ``stride(0) == 1`` contract.
    """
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
            if callable(getattr(t, "is_contiguous", None)):
                ok = bool(t.is_contiguous())
            else:
                ok = True
        else:
            ok = len(shape) == 2 and len(strides) == 2 and int(strides[0]) == 1
        if not ok:
            return f"output_layout: output {out_idx} requires {layout} layout; got shape={shape}, strides={strides}"
    return None


def _dtype_tag(dt) -> str:
    s = str(dt).lower().replace("torch.", "")
    return s


def resolve_reference_tolerance(ref_dtype, default_atol: float = 1e-2, default_rtol: float = 1e-2) -> tuple:
    """Derive ``(kind, atol, rtol)`` strictly from the reference tensor's dtype.

    ``kind`` is ``"boolean"``, ``"integer"``, or ``"float"``. A candidate cannot widen tolerance by
    returning a coarser floating dtype (``tolerance_from_reference_only=True``).
    """
    tag = _dtype_tag(ref_dtype)
    if tag in ("bool", "boolean"):
        return ("boolean", 0.0, 0.0)
    if any(tag == k or tag.endswith("." + k) for k in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "long", "int", "short", "byte")):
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
    immediately clear ``exc.__traceback__`` to unpin GPU tensor frames, and reclaim cache.

    Returns ``(is_oom, stage_tag, formatted_message)``.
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


