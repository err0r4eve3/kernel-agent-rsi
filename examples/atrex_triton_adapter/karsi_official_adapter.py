#!/usr/bin/env python3
"""Framework-owned kernel-agent-rsi harness for OFFICIAL Atrex-Bench v0.1.0 operators.

Upgraded for Campaign RSI vNext (M2):
- Pure-kernel gpu_event_us aligned 1-for-1 with official scripts/run_eval.py
  (CUDA stream event bracketed directly behind L2 cache clear without inner host sync,
  eliminating ~49 us Python dispatch distortion) + auxiliary wall_us diagnostic
- Triton compilation metadata extraction: n_regs, n_spills, shared_bytes
- Operator parameter corner correctness & anti-eager-fallback checks (e.g. moe grouped
  routing num_expert_groups > 0, causal_conv1d 1<L<128 & activation=None, fused_qkv_rope
  qkv_bias & T>1, silu_and_mul unaligned odd dims, fused_add_rms_norm custom eps)
- Fixed resident worker _bench_one tuple unpacking & post_bench_replay propagation
- Subcommands: compile | reference | check | check-multi | bench | bench-multi | profile | resident
"""
import argparse
import ast
import glob
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time

_SHARED_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_shared"))
if _SHARED_DIR not in sys.path:
    sys.path.insert(0, _SHARED_DIR)

from karsi_py_eval import (  # noqa: E402
    alloc_clean_l2_flush,
    build_extreme_ragged_seqlens,
    build_zipfian_gating_logits,
    build_zipfian_topk_ids,
    capture_torch_subkernel_hotspots,
    check_graph_capture,
    check_raw_outputs_integrity,
    classify_oom_exception as classify_oom_exc,
    detect_overlapping_output_indices,
    exact_median_us,
    extract_triton_compile_metadata,
    export_lowered_ir_artifacts,
    fast_native_signature,
    flush_l2_readonly,
    kernel_binaries,
    measure_synchronized_wall_us,
    normalized_ast,
    power_of_two_fullscale_divisor,
    preload_gpu_steady,
    queue_stream_busy_guard,
    sha256_file as _sha256_file,
    summarize_routing_skew,
)

ORACLE_POINTS = 4096
ORACLE_CONFIG = {
    "median_atol": 1e-3,
    "p99_atol": 1e-2,
    "max_atol": 5e-2,
    "min_cosine": 0.999,
    "max_norm_ratio_err": 1e-2,
}


def _fp8_dtype_spec_map():
    """Return {torch_fp8_dtype: (ulp_tag, mantissa_bits, min_normal_exp)} for available FP8 types."""
    import torch

    specs = {}
    for attr, tag, mant, min_exp in (
        ("float8_e4m3fn", "fp8_e4m3fn", 3, -6),
        ("float8_e4m3fnuz", "fp8_e4m3fnuz", 3, -7),
        ("float8_e5m2", "fp8_e5m2", 2, -14),
        ("float8_e5m2fnuz", "fp8_e5m2fnuz", 2, -15),
    ):
        dt = getattr(torch, attr, None)
        if dt is not None:
            specs[dt] = (tag, mant, min_exp)
    return specs


def oracle_config_for_outputs(ref_list) -> dict:
    """Return framework oracle tolerance config, tagging 8-bit FP8 outputs explicitly."""
    import torch

    fp8_specs = _fp8_dtype_spec_map()
    for t in ref_list or ():
        if torch.is_tensor(t) and t.dtype in fp8_specs:
            tag = fp8_specs[t.dtype][0]
            return {
                "median_atol": 1e-2,
                "p99_atol": 8e-2,
                "max_atol": 0.15,
                "min_cosine": 0.999,
                "max_norm_ratio_err": 1e-2,
                "ulp_dtype": tag,
            }
    return ORACLE_CONFIG


def die(msg, code=1):
    sys.stderr.write(msg.rstrip() + "\n")
    sys.exit(code)


def _load_py(path, mod_name):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def module_has_triton_jit(mod_or_path) -> bool:
    src = ""
    if isinstance(mod_or_path, str) and os.path.isfile(mod_or_path):
        with open(mod_or_path, errors="ignore") as f:
            src = f.read()
    else:
        p = getattr(mod_or_path, "__file__", "") or ""
        if p and os.path.isfile(p):
            with open(p, errors="ignore") as f:
                src = f.read()
    if not src:
        return False
    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    seg = ast.unparse(dec) if hasattr(ast, "unparse") else ""
                    if "triton.jit" in seg or seg == "jit":
                        return True
    except Exception:
        pass
    return any(ln.lstrip().startswith("@triton.") for ln in src.splitlines())


class ResidentCaseCache:
    """Tracks preflight-verified (src_sha, case, seed) entries and evicts poisoned inputs on mutation."""

    def __init__(self):
        self.verified: dict[tuple[str, int, int], tuple[str, dict, dict]] = {}
        self.meta: dict[tuple[str, int], dict] = {}
        self.file_hashes: dict[tuple[str, int, int], str] = {}

    def get_verified(self, src_sha: str, case: int, seed: int):
        return self.verified.get((src_sha, case, seed))

    def put_verified(self, src_sha: str, case: int, seed: int, oracle_path: str, sa: dict, sb: dict, meta: dict):
        self.verified[(src_sha, case, seed)] = (oracle_path, sa, sb)
        self.meta[(src_sha, case)] = dict(meta or {})

    def get_meta(self, src_sha: str, case: int) -> dict:
        return dict(self.meta.get((src_sha, case)) or {})

    def evict_on_mutation(
        self,
        src_sha: str,
        case: int,
        seed: int,
        data_cache: dict,
        replay_cache: dict,
        replay_offset: int,
        *,
        data_key=None,
        data_bytes: list[int] | None = None,
    ):
        self.verified.pop((src_sha, case, seed), None)
        if data_key is not None:
            removed = data_cache.pop(data_key, None)
            if removed is not None and data_bytes is not None and isinstance(removed, tuple) and len(removed) >= 2 and isinstance(removed[1], int):
                data_bytes[0] = max(0, data_bytes[0] - removed[1])
        else:
            for dk in [k for k in list(data_cache.keys()) if isinstance(k, tuple) and len(k) >= 2 and k[0] == case and k[1] == seed]:
                removed = data_cache.pop(dk, None)
                if removed is not None and data_bytes is not None and isinstance(removed, tuple) and len(removed) >= 2 and isinstance(removed[1], int):
                    data_bytes[0] = max(0, data_bytes[0] - removed[1])
        for rk in [k for k in list(replay_cache.keys()) if isinstance(k, tuple) and len(k) >= 2 and k[0] == case and k[1] == seed + replay_offset]:
            replay_cache.pop(rk, None)


def as_tuple(res):
    if isinstance(res, dict):
        return tuple(res[k] for k in sorted(res.keys()))
    if isinstance(res, (list, tuple)):
        return tuple(res)
    return (res,)


def profile_ref_suffix(profile: str = "standard", zipf_alpha: float = 1.3) -> str:
    """File-name part that separates the reference outputs of each workload profile."""
    if profile != "skew":
        return ""
    return f"_skew_a{float(zipf_alpha)!r}".replace(".", "p")


def problem_ref_cache_dir(problem_dir: str, cache_root: str = "") -> str:
    """Directory keyed by everything that decides a reference output besides case, seed and profile:
    the problem files, this adapter, its shared rules and the seed offset of query B."""
    root = cache_root or os.environ.get("KARSI_OFF_REF_CACHE_DIR", "") or os.path.join("/tmp", "karsi-off-ref-cache")
    paths = [os.path.join(problem_dir, name) for name in ("reference.py", "input.py", "shapes.json", "metadata.json")]
    paths += [os.path.abspath(__file__), sys.modules["karsi_py_eval"].__file__]
    identity = [["query_b_seed_offset", int(os.environ.get("KARSI_QUERY_B_SEED_OFFSET", "7919"))]]
    for fp in paths:
        digest = ""
        if os.path.isfile(fp):
            with open(fp, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
        identity.append([os.path.basename(fp), digest])
    tag = hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()[:16]
    base = os.path.basename(os.path.normpath(problem_dir)) or "problem"
    return os.path.join(root, f"{base}_{tag}")


def _estimate_tensor_bytes(obj) -> int:
    import torch

    is_t = getattr(torch, "is_tensor", None)
    if callable(is_t) and is_t(obj):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, dict):
        return sum(_estimate_tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_estimate_tensor_bytes(v) for v in obj)
    return 0


def _fast_torch_save(obj, path: str):
    import torch

    # Skip Python zipfile CRC32 framing on multi-hundred-MiB tensors (>=128 MiB); torch.load reads both formats seamlessly.
    if _estimate_tensor_bytes(obj) >= (128 << 20):
        torch.save(obj, path, _use_new_zipfile_serialization=False)
    else:
        torch.save(obj, path)


def load_or_cache_replay_outputs(problem_dir: str, case: int, rep_seed: int, compute_fn, cache_root: str = "", *, profile_suffix: str):
    import torch

    rep_disk_dir = problem_ref_cache_dir(problem_dir, cache_root=cache_root)
    rep_disk_path = os.path.join(rep_disk_dir, f"replay_case_{int(case)}_seed_{int(rep_seed)}{profile_suffix}.pt")
    if os.path.exists(rep_disk_path):
        try:
            cached = torch.load(rep_disk_path, map_location="cpu")
            if isinstance(cached, list) and cached:
                return cached, True
        except Exception:
            pass
    want_rep = compute_fn()
    try:
        os.makedirs(rep_disk_dir, exist_ok=True)
        tmp_p = f"{rep_disk_path}.{os.getpid()}.tmp"
        _fast_torch_save(want_rep, tmp_p)
        os.replace(tmp_p, rep_disk_path)
    except Exception:
        pass
    return want_rep, False


def compare_tensors(name, got, want, atol, rtol, allow_fp32_from_16bit: bool = False):
    import torch

    if got.shape != want.shape:
        return f"{name}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    is_want_bool = want.dtype == torch.bool
    is_got_bool = got.dtype == torch.bool
    int_dtypes = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    is_want_int = want.dtype in int_dtypes
    is_got_int = got.dtype in int_dtypes
    dev = got.device if got.is_cuda else torch.device("cpu")
    if is_want_bool or is_got_bool:
        if not (is_want_bool and is_got_bool):
            return f"dtype_mismatch: {name} boolean output kind mismatch: got {got.dtype}, expected {want.dtype}"
        g_b = got.detach().to(device=dev)
        w_b = want.detach().to(device=dev)
        bad = g_b != w_b
        bad_cnt = int(bad.sum().item())
        if bad_cnt > 0:
            return f"{name}: {bad_cnt}/{bad.numel()} boolean elements mismatch"
        return None
    if is_want_int or is_got_int:
        if not (is_want_int and is_got_int):
            return f"dtype_mismatch: {name} integer output kind mismatch: got {got.dtype}, expected {want.dtype}"
        g_i64 = got.detach().to(device=dev, dtype=torch.int64)
        w_i64 = want.detach().to(device=dev, dtype=torch.int64)
        want_signed = torch.iinfo(want.dtype).min < 0
        got_signed = torch.iinfo(got.dtype).min < 0
        if want_signed != got_signed:
            signed_t = w_i64 if want_signed else g_i64
            if bool((signed_t < 0).any().item()):
                return f"dtype_mismatch: {name} negative signed integer cannot equal unsigned integer"
        bad = g_i64 != w_i64
        bad_cnt = int(bad.sum().item())
        if bad_cnt > 0:
            return f"{name}: {bad_cnt}/{bad.numel()} integer elements mismatch"
        return None
    fp8_specs = _fp8_dtype_spec_map()
    is_want_fp8 = want.dtype in fp8_specs
    is_got_fp8 = got.dtype in fp8_specs
    if is_want_fp8 or is_got_fp8:
        if got.dtype != want.dtype:
            return (
                f"dtype_mismatch: {name} FP8 dialect mismatch: got {got.dtype}, expected {want.dtype} "
                "(exact FP8 format parity required)"
            )
    # Reference-locked floating-point tolerance: a candidate returning bf16/fp16 when reference
    # is fp32/fp64 is rejected rather than widening tolerance to 1e-2.
    prec_rank = {
        torch.float16: 2,
        torch.bfloat16: 2,
        torch.float32: 3,
        torch.float64: 4,
    }
    if want.dtype in prec_rank and got.dtype in prec_rank and prec_rank[got.dtype] < prec_rank[want.dtype]:
        return (
            f"dtype_mismatch: {name} precision downgrade from reference {want.dtype} to {got.dtype} "
            "is forbidden (reference-locked tolerance)"
        )
    ref_tol = {
        torch.float64: (1e-6, 1e-6),
        torch.float32: (1e-4, 1e-4),
        torch.float16: (1e-2, 1e-2),
        torch.bfloat16: (1e-2, 1e-2),
    }
    if want.dtype in ref_tol:
        if want.dtype == torch.float32 and allow_fp32_from_16bit:
            # Fused 16-bit normalization + FP8 quantization tuples (e.g. fused_rmsnorm_quant returning
            # (fp8_q, fp32_scale, bf16_residual)) derive fp32 scale = amax(bf16_normed) / fp8_max from a
            # 16-bit rounded intermediate, where a 1-BF16-ULP midpoint flip shifts scale by 2^-7 (~0.78% rel,
            # ~1.3e-4 abs). Bound to (1e-3, 1e-2) while keeping dtype-downgrade rejection strict above.
            eff_atol = min(float(atol), 1e-3)
            eff_rtol = min(float(rtol), 1e-2)
        elif want.dtype in (torch.float32, torch.float64):
            eff_atol = min(float(atol), ref_tol[want.dtype][0])
            eff_rtol = min(float(rtol), ref_tol[want.dtype][1])
        else:
            eff_atol, eff_rtol = float(atol), float(rtol)
    else:
        eff_atol, eff_rtol = float(atol), float(rtol)
    # Chunked 1D comparison (16M elements = 64 MiB fp32 per chunk) avoids PyTorch CUDA's
    # O(N * ndim * 8) at::nonzero index allocation on multi-dimensional boolean masks (which
    # allocated 17.44 GiB on 4D [1116, 32, 128, 128] tensors) and avoids copying multi-GiB
    # CPU reference tensors onto GPU at once.
    n_elem = int(got.numel())
    if n_elem == 0:
        return None
    chunk_elems = 16 * 1024 * 1024
    g_flat = got.detach().reshape(-1)
    w_flat = want.detach().reshape(-1)

    e4m3_cliff = None
    if is_want_fp8 and want.dtype == getattr(torch, "float8_e4m3fn", None):
        e4m3_cliff = 416.0
    elif is_want_fp8 and want.dtype == getattr(torch, "float8_e4m3fnuz", None):
        e4m3_cliff = 224.0

    for start in range(0, n_elem, chunk_elems):
        end = min(start + chunk_elems, n_elem)
        gc = g_flat[start:end].to(device=dev, dtype=torch.float32)
        wc = w_flat[start:end].to(device=dev, dtype=torch.float32)
        g_nan = torch.isnan(gc)
        w_nan = torch.isnan(wc)
        nan_mismatch = g_nan != w_nan
        if bool(nan_mismatch.any().item()):
            # E4M3 formats (float8_e4m3fn max=448, float8_e4m3fnuz max=240) lack +/-Inf encodings and represent
            # non-saturating overflow (> finfo.max + 0.5 ULP) as NaN. Permit NaN <-> top-bin finite discrepancy
            # strictly at the overflow saturation cliff (|finite_side| >= finfo.max - 1_ULP); any interior NaN fails closed.
            if e4m3_cliff is not None:
                finite_side_abs = torch.where(w_nan, gc.abs(), wc.abs())
                illegal_nan = nan_mismatch & ~(finite_side_abs >= e4m3_cliff)
            else:
                illegal_nan = nan_mismatch
            if bool(illegal_nan.any().item()):
                rel_idx = int(torch.nonzero(illegal_nan)[0].item())
                idx = start + rel_idx
                if bool(g_nan[rel_idx].item()):
                    return f"{name}: NaN detected in output at flat idx {idx} (want {float(wc[rel_idx].item()):.5g})"
                return f"{name}: expected NaN mask mismatch at flat idx {idx} (got {float(gc[rel_idx].item()):.5g})"

    inf_bad_cnt = 0
    first_inf_idx = -1
    first_inf_gv = 0.0
    first_inf_wv = 0.0
    for start in range(0, n_elem, chunk_elems):
        end = min(start + chunk_elems, n_elem)
        gc = g_flat[start:end].to(device=dev, dtype=torch.float32)
        wc = w_flat[start:end].to(device=dev, dtype=torch.float32)
        inf_bad = (torch.isposinf(gc) != torch.isposinf(wc)) | (torch.isneginf(gc) != torch.isneginf(wc))
        cnt = int(inf_bad.sum().item())
        if cnt > 0:
            if first_inf_idx < 0:
                rel_idx = int(torch.nonzero(inf_bad)[0].item())
                first_inf_idx = start + rel_idx
                first_inf_gv = float(gc[rel_idx].item())
                first_inf_wv = float(wc[rel_idx].item())
            inf_bad_cnt += cnt
    if inf_bad_cnt > 0:
        return (
            f"{name}: {inf_bad_cnt}/{n_elem} signed-infinity mask elements mismatch; "
            f"first bad flat idx {first_inf_idx}: got {first_inf_gv:.5g} want {first_inf_wv:.5g}"
        )

    bad_cnt = 0
    first_bad_idx = -1
    first_bad_gv = 0.0
    first_bad_wv = 0.0
    max_abs_err = 0.0
    for start in range(0, n_elem, chunk_elems):
        end = min(start + chunk_elems, n_elem)
        gc = g_flat[start:end].to(device=dev, dtype=torch.float32)
        wc = w_flat[start:end].to(device=dev, dtype=torch.float32)
        finite_mask = torch.isfinite(wc) & torch.isfinite(gc)
        if not bool(finite_mask.any().item()):
            continue
        wv_abs = torch.where(finite_mask, wc.abs(), torch.zeros_like(wc))
        diff = torch.where(finite_mask, (gc - wc).abs(), torch.zeros_like(wc))
        if is_want_fp8:
            _, mant_bits, min_exp = fp8_specs[want.dtype]
            exp_w = torch.where(
                wv_abs > 0.0,
                torch.floor(torch.log2(torch.clamp(wv_abs, min=2.0 ** -30))),
                torch.full_like(wv_abs, float(min_exp)),
            )
            ulp_w = torch.ldexp(
                torch.ones_like(wv_abs),
                (torch.clamp(exp_w, min=float(min_exp)) - float(mant_bits)).to(torch.int32),
            )
            tol = ulp_w + eff_atol + eff_rtol * wv_abs
        else:
            tol = eff_atol + eff_rtol * wv_abs
        bad = finite_mask & (diff > tol)
        cnt = int(bad.sum().item())
        if cnt > 0:
            chunk_mx = float(diff.max().item())
            if chunk_mx > max_abs_err:
                max_abs_err = chunk_mx
            if first_bad_idx < 0:
                rel_idx = int(torch.nonzero(bad)[0].item())
                first_bad_idx = start + rel_idx
                first_bad_gv = float(gc[rel_idx].item())
                first_bad_wv = float(wc[rel_idx].item())
            bad_cnt += cnt
    if bad_cnt > 0:
        return (
            f"{name}: {bad_cnt}/{n_elem} elements outside atol={eff_atol} rtol={eff_rtol}; "
            f"max_abs_err={max_abs_err:.4g}; first bad flat idx {first_bad_idx}: got {first_bad_gv:.5g} want {first_bad_wv:.5g}"
        )
    return None


def _is_bit_exact_within_topk_tie_permutation(got_ids, want_ids, want_weights) -> bool:
    """Return True iff every row mismatch between got_ids and want_ids [R, K] is a duplicate-free
    permutation of the exact same top-K expert set whose reference want_weights are bit-for-bit equal.

    PyTorch GPU aten::topk gathers top-K candidates and sorts them with an unstable 8-element BitonicSort
    on values without index tie-breaking (e.g. reversing [87, 109] -> [109, 87] when two fp32 inputs are
    bit-identical 0x3fdc70ba). Any boundary expert change, duplicate ID, or swap across distinct reference
    weights returns False so strict integer checking fails closed.
    """
    import torch

    if got_ids.ndim != 2 or got_ids.shape != want_ids.shape or want_weights.shape != want_ids.shape:
        return False
    dev = want_ids.device
    g = got_ids.detach().to(device=dev, dtype=want_ids.dtype)
    w = want_ids.detach()
    bad_rows = torch.nonzero((g != w).any(dim=-1)).flatten()
    if bad_rows.numel() == 0 or bad_rows.numel() > 16:
        return False
    ww = want_weights.detach().to(device="cpu", dtype=torch.float32)
    g_cpu = g[bad_rows].to("cpu").tolist()
    w_cpu = w[bad_rows].to("cpu").tolist()
    ww_cpu = ww[bad_rows.to("cpu")].tolist()
    k_len = want_ids.shape[1]
    for g_row, w_row, ww_row in zip(g_cpu, w_cpu, ww_cpu):
        if len(set(g_row)) != k_len or set(g_row) != set(w_row):
            return False
        id_to_ref_w = {eid: rw for eid, rw in zip(w_row, ww_row)}
        for k_idx in range(k_len):
            if g_row[k_idx] != w_row[k_idx]:
                # Require exact IEEE-754 float32 equality in reference weights (zero atol slack).
                if id_to_ref_w[g_row[k_idx]] != ww_row[k_idx]:
                    return False
    return True


def compare_output_list(prefix: str, got_list, want_list, atol: float, rtol: float) -> list[str]:
    """Compare all outputs of one call; keeps boundary/set integer equality strict while canonicalizing
    unstable GPU aten::topk bitonic permutations on bit-identical reference ties and diagnosing 1-ULP flips."""
    import torch

    int_dtypes = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool)
    fp8_specs = _fp8_dtype_spec_map()
    has_fp8_and_16bit = (
        any(torch.is_tensor(w) and w.dtype in fp8_specs for w in want_list)
        and any(torch.is_tensor(w) and w.dtype in (torch.bfloat16, torch.float16) for w in want_list)
    )
    per_out_err = []
    passing_floats = []
    for i in range(len(want_list)):
        w = want_list[i]
        g = got_list[i]
        err = compare_tensors(
            f"{prefix}.out{i}",
            g,
            w,
            atol,
            rtol,
            allow_fp32_from_16bit=(has_fp8_and_16bit and torch.is_tensor(w) and w.dtype == torch.float32),
        )
        per_out_err.append((i, err, g, w))
        if err is None and w.dtype not in int_dtypes:
            passing_floats.append(w)

    errors = []
    for i, err, g, w in per_out_err:
        if err is None:
            continue
        if passing_floats and w.dtype in int_dtypes and "integer elements mismatch" in err:
            try:
                tail = err.split(": ", 1)[1]
                frac = tail.split(" ", 1)[0]
                k_str, n_str = frac.split("/", 1)
                k_bad, n_tot = int(k_str), int(n_str)
            except Exception:
                k_bad, n_tot = 0, 0
            if 0 < k_bad <= max(8, n_tot // 50):
                if any(
                    fw.shape == w.shape and _is_bit_exact_within_topk_tie_permutation(g, w, fw)
                    for fw in passing_floats
                ):
                    continue
                err += (
                    " [near-tie top-k index flip: weights matched within tolerance while sparse integer IDs flipped — "
                    "nonlinear exp/softmax rounding or non-unique tie-breaking altered expert selection; "
                    "fix: select group-max and top-k monotonically on raw pre-exp fp32 logits with lowest-index tie-break, "
                    "then compute fp32 softmax weights]"
                )
        errors.append(err)
    return errors


def make_runner(mod, init_kw):
    if hasattr(mod, "Model"):
        m = mod.Model(**init_kw).eval()
        return lambda **kw: m(**kw)
    if hasattr(mod, "run"):
        return mod.run
    raise RuntimeError("candidate module must define class Model(nn.Module) or run(...)")


def _corner_specs_for_operator(op_name: str, device: str):
    """Build deterministic parameter corner cases for each Atrex operator."""
    import torch

    corners = []
    if op_name == "moe_topk_gating_softmax":
        for label, init_kw, tok, ne in [
            ("grouped_4x2_n64", {"top_k": 4, "num_expert_groups": 4, "topk_group": 2}, 33, 64),
            ("grouped_8x4_n256", {"top_k": 8, "num_expert_groups": 8, "topk_group": 4}, 17, 256),
        ]:
            def _mk(t=tok, e=ne):
                torch.manual_seed(20261224)
                return {"gating_output": torch.randn(t, e, dtype=torch.float32, device=device)}
            corners.append((label, init_kw, _mk, ("aten::_softmax", "aten::softmax", "aten::topk")))

        def _mk_near_tie():
            torch.manual_seed(20261230)
            x = torch.randn(64, 128, dtype=torch.float32, device=device)
            # Inject tight fp32 boundary gaps (~8-32 ULPs) that remain strictly ordered in fp32
            # while catching broken bf16/fp16 downcasts or corrupted top-k masking.
            vals, idx = torch.topk(x, k=9, dim=-1)
            for r in range(64):
                v7 = vals[r, 7]
                delta = torch.ldexp(torch.tensor(1.0, dtype=torch.float32, device=device), torch.tensor(-19 + (r % 3), device=device))
                x[r, idx[r, 8]] = v7 - delta * (1.0 + 0.25 * (r % 4))
            return {"gating_output": x}

        corners.append(("near_tie_fp32_n128", {"top_k": 8}, _mk_near_tie, ("aten::_softmax", "aten::softmax", "aten::topk")))

        def _mk_moe_gating_zipf():
            logits_rows = build_zipfian_gating_logits(128, 256, 8, alpha=1.25, seed=20261226, empty_expert_fraction=0.25)
            return {"gating_output": torch.tensor(logits_rows, dtype=torch.float32, device=device)}

        corners.append(("zipf_a1p25_skew_e256", {"top_k": 8}, _mk_moe_gating_zipf, ("aten::_softmax", "aten::softmax", "aten::topk")))
    elif op_name == "causal_conv1d":
        for label, act, c, l in [
            ("mid_L32_silu", "silu", 64, 32),
            ("short_L3_no_act", None, 64, 3),
        ]:
            def _mk(ch=c, seq=l):
                torch.manual_seed(20261224 + seq)
                return {
                    "x": torch.randn(ch, seq, dtype=torch.bfloat16, device=device),
                    "weight": torch.randn(ch, 4, dtype=torch.bfloat16, device=device),
                    "bias": torch.randn(ch, dtype=torch.bfloat16, device=device),
                    "initial_state": torch.randn(1, ch, 4, dtype=torch.bfloat16, device=device),
                }
            corners.append((label, {"activation": act}, _mk, ("aten::conv1d", "aten::cudnn_convolution")))
    elif op_name == "fused_qkv_rope":
        def _mk_bias_partial():
            torch.manual_seed(20261225)
            nh, nkv, hd = 8, 2, 64
            tot = (nh + 2 * nkv) * hd
            return {
                "qkv": torch.randn(5, tot, dtype=torch.bfloat16, device=device),
                "positions": torch.arange(5, dtype=torch.int64, device=device),
                "qkv_bias": torch.randn(tot, dtype=torch.bfloat16, device=device),
            }
        corners.append((
            "bias_T5_partial_rope",
            {"num_heads": 8, "num_kv_heads": 2, "head_dim": 64, "rope_dim": 32, "rope_base": 10000.0},
            _mk_bias_partial,
            (),
        ))
    elif op_name == "silu_and_mul":
        def _mk_unaligned():
            torch.manual_seed(20261226)
            return {"x": torch.randn(7, 1538, dtype=torch.bfloat16, device=device)}
        corners.append(("odd_rows7_split769", {}, _mk_unaligned, ("aten::silu",)))
    elif op_name == "fused_add_rms_norm":
        def _mk_eps():
            torch.manual_seed(20261227)
            return {
                "x": torch.randn(13, 1536, dtype=torch.bfloat16, device=device),
                "residual": torch.randn(13, 1536, dtype=torch.bfloat16, device=device),
                "weight": torch.randn(1536, dtype=torch.bfloat16, device=device),
            }
        corners.append(("odd_rows13_eps1e5", {"eps": 1e-5}, _mk_eps, ()))
    elif op_name == "mla_decode_attention":
        def _mk_hetero():
            torch.manual_seed(20261228)
            nh, lora, rope = 16, 512, 64
            lens = [1, 19, 129]
            return {
                "q": torch.randn(len(lens), nh, lora + rope, dtype=torch.bfloat16, device=device),
                "kv_cache": torch.randn(sum(lens), 1, lora + rope, dtype=torch.bfloat16, device=device),
                "seq_lens": torch.tensor(lens, dtype=torch.int32, device=device),
            }
        corners.append((
            "hetero_seqlens_1_19_129",
            {"nhead": 16, "kv_lora_rank": 512, "qk_rope_head_dim": 64},
            _mk_hetero,
            ("aten::scaled_dot_product_attention",),
        ))

        def _mk_mla_extreme_ragged():
            torch.manual_seed(20261260)
            nh, lora, rope = 16, 512, 64
            lens = build_extreme_ragged_seqlens(8, 1024, seed=20261260, include_empty=False, hot_share=0.80)
            return {
                "q": torch.randn(len(lens), nh, lora + rope, dtype=torch.bfloat16, device=device),
                "kv_cache": torch.randn(sum(lens), 1, lora + rope, dtype=torch.bfloat16, device=device),
                "seq_lens": torch.tensor(lens, dtype=torch.int32, device=device),
            }

        corners.append((
            "extreme_ragged_seqlens_b8_1024",
            {"nhead": 16, "kv_lora_rank": 512, "qk_rope_head_dim": 64},
            _mk_mla_extreme_ragged,
            ("aten::scaled_dot_product_attention",),
        ))
    elif op_name == "gated_delta_rule_update":
        def _mk_gdn_sparse():
            torch.manual_seed(20261231)
            B, T, HQ, HV, K, V, S = 3, 5, 4, 8, 64, 64, 4
            return {
                "A_log": torch.randn(HV, dtype=torch.float32, device=device) * 0.1,
                "a": torch.randn(B, T, HV, dtype=torch.bfloat16, device=device) * 0.5,
                "dt_bias": torch.randn(HV, dtype=torch.bfloat16, device=device) * 0.5,
                "q": torch.randn(B, T, HQ, K, dtype=torch.bfloat16, device=device) * 0.2,
                "k": torch.randn(B, T, HQ, K, dtype=torch.bfloat16, device=device) * 0.2,
                "v": torch.randn(B, T, HV, V, dtype=torch.bfloat16, device=device) * 0.2,
                "b": torch.randn(B, T, HV, dtype=torch.bfloat16, device=device) * 0.5,
                "initial_state": torch.randn(S, HV, K, V, dtype=torch.float32, device=device) * 0.1,
                "initial_state_indices": torch.tensor([3, 0, 2], dtype=torch.int32, device=device),
            }
        corners.append((
            "sparse_state_no_l2_custom_scale",
            {"softplus_beta": 2.0, "softplus_threshold": 5.0, "scale": 0.125, "use_qk_l2norm": False},
            _mk_gdn_sparse,
            (),
        ))
    elif op_name == "mrope":
        def _mk_mrope_interleaved():
            torch.manual_seed(20261232)
            T, HQ, HKV, HD, RD = 11, 8, 2, 128, 64
            half = RD // 2
            ang = torch.randn(3, T, half, dtype=torch.float32, device=device) * 0.2
            return {
                "q": torch.randn(T, HQ * HD, dtype=torch.bfloat16, device=device),
                "k": torch.randn(T, HKV * HD, dtype=torch.bfloat16, device=device),
                "cos": torch.cos(ang),
                "sin": torch.sin(ang),
            }
        corners.append((
            "interleaved_gptj_partial_rotary64",
            {"head_size": 128, "rotary_dim": 64, "mrope_section": [8, 12, 12], "mrope_interleaved": True, "is_neox_style": False},
            _mk_mrope_interleaved,
            (),
        ))
    elif op_name == "topk_filter":
        def _mk_topk_ties():
            torch.manual_seed(20261233)
            x = torch.randn(5, 257, dtype=torch.float32, device=device)
            # Duplicate the top-4 boundary threshold across 3 columns to verify strict `< threshold` retention.
            vals, idx = torch.topk(x, k=4, dim=-1)
            for r in range(5):
                thr = vals[r, 3]
                x[r, (idx[r, 3].item() + 17) % 257] = thr
                x[r, (idx[r, 3].item() + 89) % 257] = thr
            return {"logits": x}
        corners.append(("top4_boundary_ties_v257", {"top_k": 4}, _mk_topk_ties, ("aten::topk",)))
        def _mk_topk_clamp():
            torch.manual_seed(20261234)
            return {"logits": torch.randn(3, 19, dtype=torch.float32, device=device)}
        corners.append(("k_gt_vocab_clamp", {"top_k": 50}, _mk_topk_clamp, ("aten::topk",)))
    elif op_name == "moe_align_block_size":
        def _mk_moe_align_sparse():
            torch.manual_seed(20261235)
            # 5 tokens x top_k=3 across 16 experts => many empty experts + non-multiple-of-64 padding.
            return {"topk_ids": torch.randint(0, 16, (5, 3), dtype=torch.int32, device=device)}
        corners.append(("sparse_empty_experts_b64", {"block_size": 64, "num_experts": 16}, _mk_moe_align_sparse, ("aten::nonzero",)))

        def _mk_moe_align_zipf():
            rows = build_zipfian_topk_ids(256, 256, 8, alpha=1.35, seed=20261261, empty_expert_fraction=0.25)
            return {"topk_ids": torch.tensor(rows, dtype=torch.int32, device=device)}

        corners.append(("zipf_a1p35_hot_empty_e256", {"block_size": 64, "num_experts": 256}, _mk_moe_align_zipf, ("aten::nonzero",)))
    elif op_name == "fused_qk_rmsnorm":
        def _mk_qk_multi():
            torch.manual_seed(20261236)
            T, HQ, HKV, HD = 17, 16, 2, 64
            return {
                "hidden_states": torch.randn(T, (HQ + 2 * HKV) * HD, dtype=torch.bfloat16, device=device),
                "q_weight": torch.randn(HD, dtype=torch.bfloat16, device=device),
                "k_weight": torch.randn(HD, dtype=torch.bfloat16, device=device),
            }
        corners.append(("multi_tok17_bf16_hd64_eps1e5", {"head_num": 16, "kv_head_num": 2, "size_per_head": 64, "eps": 1e-5}, _mk_qk_multi, ()))
    elif op_name == "paged_attention_decode":
        def _mk_paged_shuffled():
            torch.manual_seed(20261237)
            num_seqs, hq, hkv, hd, bs = 3, 8, 2, 128, 16
            max_blks = 3
            num_blocks = 16
            x = 8
            perm = torch.randperm(num_blocks, dtype=torch.int32, device=device)
            bt = perm[: num_seqs * max_blks].reshape(num_seqs, max_blks)
            return {
                "query": torch.randn(num_seqs, hq, hd, dtype=torch.bfloat16, device=device),
                "k_cache": torch.randn(num_blocks, hkv, hd // x, bs, x, dtype=torch.bfloat16, device=device),
                "v_cache": torch.randn(num_blocks, hkv, hd, bs, dtype=torch.bfloat16, device=device),
                "block_tables": bt,
                "seq_lens": torch.tensor([0, 19, 37], dtype=torch.int32, device=device),
            }
        corners.append(("shuffled_blocks_ragged_0_19_37", {}, _mk_paged_shuffled, ("aten::scaled_dot_product_attention",)))

        def _mk_paged_extreme_ragged():
            torch.manual_seed(20261262)
            num_seqs, hq, hkv, hd, bs = 8, 8, 2, 128, 16
            lens = build_extreme_ragged_seqlens(num_seqs, 512, seed=20261262, include_empty=True, hot_share=0.75)
            max_blks = max(1, (max(lens) + bs - 1) // bs)
            num_blocks = max(num_seqs * max_blks, 32)
            x = 8
            perm = torch.randperm(num_blocks, dtype=torch.int32, device=device)
            bt = perm[: num_seqs * max_blks].reshape(num_seqs, max_blks)
            return {
                "query": torch.randn(num_seqs, hq, hd, dtype=torch.bfloat16, device=device),
                "k_cache": torch.randn(num_blocks, hkv, hd // x, bs, x, dtype=torch.bfloat16, device=device),
                "v_cache": torch.randn(num_blocks, hkv, hd, bs, dtype=torch.bfloat16, device=device),
                "block_tables": bt,
                "seq_lens": torch.tensor(lens, dtype=torch.int32, device=device),
            }

        corners.append(("extreme_ragged_seqlens_b8_512", {}, _mk_paged_extreme_ragged, ("aten::scaled_dot_product_attention",)))
    elif op_name == "reshape_and_cache":
        def _mk_cache_neg_and_nonzero():
            torch.manual_seed(20261238)
            ntok, nh, hd, bs, nblks = 7, 4, 64, 16, 2
            # Non-zero existing cache + shuffled non-contiguous slots + negative (-1) masked tokens.
            slots = torch.tensor([19, -1, 3, 27, -1, 0, 14], dtype=torch.long, device=device)
            return {
                "key": torch.randn(ntok, nh, hd, dtype=torch.bfloat16, device=device),
                "value": torch.randn(ntok, nh, hd, dtype=torch.bfloat16, device=device),
                "key_cache": torch.randn(nblks, bs, nh, hd, dtype=torch.bfloat16, device=device),
                "value_cache": torch.randn(nblks, bs, nh, hd, dtype=torch.bfloat16, device=device),
                "slot_mapping": slots,
            }
        corners.append(("shuffled_slots_neg1_nonzero_cache", {}, _mk_cache_neg_and_nonzero, ()))
    elif op_name == "moe_sum_reduce":
        def _mk_sum_reduce_nonunit():
            torch.manual_seed(20261239)
            return {"expert_outputs": torch.randn(19, 5, 769, dtype=torch.bfloat16, device=device) * 0.1}
        corners.append(("nonunit_scale2p5_topk5_oddH769", {"routed_scaling_factor": 2.5}, _mk_sum_reduce_nonunit, ()))
    elif op_name == "moe_count_and_sort":
        def _mk_count_sort_sparse():
            torch.manual_seed(20261240)
            return {"topk_ids": torch.randint(0, 32, (7, 3), dtype=torch.int32, device=device)}
        corners.append(("sparse_empty_experts_e32_topk3", {"num_experts": 32, "block_size": 64}, _mk_count_sort_sparse, ("aten::nonzero", "aten::_bincount")))

        def _mk_count_sort_zipf():
            rows = build_zipfian_topk_ids(256, 64, 4, alpha=1.40, seed=20261263, empty_expert_fraction=0.25)
            return {"topk_ids": torch.tensor(rows, dtype=torch.int32, device=device)}

        corners.append(("zipf_a1p40_hot_empty_e64", {"num_experts": 64, "block_size": 64}, _mk_count_sort_zipf, ("aten::nonzero", "aten::_bincount")))
    elif op_name == "linear_sigmoid_mul":
        def _mk_lin_sig_odd():
            torch.manual_seed(20261241)
            M, K, N = 7, 192, 320
            return {
                "hidden_states": torch.randn(M, K, dtype=torch.bfloat16, device=device) * 0.1,
                "weight": torch.randn(N, K, dtype=torch.bfloat16, device=device) * (K ** -0.5),
                "bias": torch.randn(N, dtype=torch.bfloat16, device=device) * 0.05,
                "post_mul_mat": torch.randn(M, N, dtype=torch.bfloat16, device=device) * 0.2,
            }
        corners.append(("odd_M7_K192_N320", {}, _mk_lin_sig_odd, ("aten::sigmoid",)))
    elif op_name == "fused_moe":
        def _mk_fused_moe_unrouted():
            torch.manual_seed(20261242)
            T, H, I, E, K = 9, 128, 64, 8, 2
            logits = torch.randn(T, E, dtype=torch.float32, device=device)
            # Force experts 3 and 6 to remain completely unrouted.
            logits[:, 3] = -1e9
            logits[:, 6] = -1e9
            tw, ti = torch.topk(logits.softmax(dim=-1), K, dim=-1)
            tw = (tw / tw.sum(dim=-1, keepdim=True)).to(torch.float32)
            return {
                "hidden_states": torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.2,
                "w1": torch.randn(E, 2 * I, H, dtype=torch.bfloat16, device=device) * (H ** -0.5),
                "w2": torch.randn(E, H, I, dtype=torch.bfloat16, device=device) * (I ** -0.5),
                "topk_weights": tw,
                "topk_ids": ti.to(torch.int32),
            }
        corners.append(("unrouted_experts_T9_E8_K2", {"num_experts": 8, "intermediate_size": 64, "top_k": 2}, _mk_fused_moe_unrouted, ("aten::index_select",)))

        def _mk_fused_moe_zipf():
            torch.manual_seed(20261264)
            T, H, I, E, K = 64, 128, 64, 32, 4
            rows = build_zipfian_topk_ids(T, E, K, alpha=1.30, seed=20261264, empty_expert_fraction=0.25)
            ti = torch.tensor(rows, dtype=torch.int32, device=device)
            tw = torch.softmax(torch.randn(T, K, dtype=torch.float32, device=device), dim=-1)
            return {
                "hidden_states": torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.2,
                "w1": torch.randn(E, 2 * I, H, dtype=torch.bfloat16, device=device) * (H ** -0.5),
                "w2": torch.randn(E, H, I, dtype=torch.bfloat16, device=device) * (I ** -0.5),
                "topk_weights": tw,
                "topk_ids": ti,
            }

        corners.append(("zipf_a1p30_hot_empty_e32", {"num_experts": 32, "intermediate_size": 64, "top_k": 4}, _mk_fused_moe_zipf, ("aten::index_select",)))
    elif op_name == "per_token_group_quant_fp8":
        def _mk_ptgq_zero_grp():
            torch.manual_seed(20261243)
            x = torch.randn(9, 192, dtype=torch.bfloat16, device=device)
            x[3, 64:128] = 0.0
            return {"x": x}
        corners.append(("odd_rows9_zero_group_g64", {"group_size": 64}, _mk_ptgq_zero_grp, ()))
    elif op_name == "fp8_dynamic_per_token_quant":
        def _mk_dyn_fp8_zero_row():
            torch.manual_seed(20261244)
            x = torch.randn(7, 320, dtype=torch.bfloat16, device=device)
            x[2] = 0.0
            return {"x": x}
        corners.append(("odd_rows7_zero_row_h320", {}, _mk_dyn_fp8_zero_row, ()))
    elif op_name == "fused_rmsnorm_quant":
        def _mk_rmsnorm_quant_cancel():
            torch.manual_seed(20261245)
            x = torch.randn(11, 256, dtype=torch.bfloat16, device=device)
            res = torch.randn(11, 256, dtype=torch.bfloat16, device=device)
            res[4] = -x[4]
            w = torch.randn(256, dtype=torch.bfloat16, device=device)
            return {"x": x, "residual": res, "weight": w}
        corners.append(("odd_rows11_zero_row_eps1e6", {"eps": 1e-6}, _mk_rmsnorm_quant_cancel, ()))
    elif op_name == "block_scaled_mm":
        def _mk_bsmm_odd():
            torch.manual_seed(20261246)
            m, n, k, gn, gk = 19, 256, 256, 128, 128
            fmax = torch.finfo(torch.float8_e4m3fn).max
            ar = torch.randn(m, k, dtype=torch.float32, device=device)
            asc = torch.clamp(ar.abs().view(m, k // gk, gk).amax(dim=-1) / fmax, min=1e-10)
            aq = (ar / asc.repeat_interleave(gk, dim=1)).clamp(-fmax, fmax).to(torch.float8_e4m3fn)
            br = torch.randn(n, k, dtype=torch.float32, device=device)
            bsc = torch.clamp(br.view(n // gn, gn, k // gk, gk).amax(dim=1).amax(dim=-1) / fmax, min=1e-10)
            bq = (br / bsc.repeat_interleave(gn, dim=0).repeat_interleave(gk, dim=1)).clamp(-fmax, fmax).to(torch.float8_e4m3fn)
            return {"a": aq, "b": bq, "a_scales": asc, "b_scales": bsc}
        corners.append(("unaligned_m19_n256_k256_g128", {"group_n": 128, "group_k": 128}, _mk_bsmm_odd, ("aten::bmm",)))
    elif op_name == "fp8_blockscale_fused_moe":
        def _mk_fp8_fmoe_unrouted():
            torch.manual_seed(20261247)
            dt = torch.float8_e4m3fnuz
            fmax = torch.finfo(dt).max
            T, H, I, E, K = 5, 256, 128, 16, 2
            h_bf = torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.03
            hb = h_bf.float().view(T, H // 128, 128)
            hs = hb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / fmax
            hq = (hb / hs).clamp(-fmax, fmax).to(dt).view(T, H)
            w1f = torch.randn(E, 2 * I, H, dtype=torch.float32, device=device)
            w1b = w1f.view(E, (2 * I) // 128, 128, H // 128, 128)
            w1s = w1b.abs().amax(dim=(2, 4), keepdim=True).clamp(min=1e-12) / fmax
            w1q = (w1b / w1s).clamp(-fmax, fmax).to(dt).view(E, 2 * I, H)
            w2f = torch.randn(E, H, I, dtype=torch.float32, device=device)
            w2b = w2f.view(E, H // 128, 128, I // 128, 128)
            w2s = w2b.abs().amax(dim=(2, 4), keepdim=True).clamp(min=1e-12) / fmax
            w2q = (w2b / w2s).clamp(-fmax, fmax).to(dt).view(E, H, I)
            logits = torch.rand(T, E, device=device)
            logits[:, 0] = -1e9
            logits[:, 7] = -1e9
            ti = torch.topk(logits, K, dim=1).indices.to(torch.int32)
            tw = torch.softmax(torch.randn(T, K, device=device), dim=-1).to(torch.float32)
            return {
                "hidden_states": hq,
                "w1": w1q,
                "w2": w2q,
                "topk_weights": tw,
                "topk_ids": ti,
                "a_scale": hs.squeeze(-1).to(torch.float32),
                "fc1_scale": w1s.squeeze(2).squeeze(-1).to(torch.float32),
                "fc2_scale": w2s.squeeze(2).squeeze(-1).to(torch.float32),
            }
        corners.append(("unrouted_experts_T5_E16_I128", {"num_experts": 16, "intermediate_size": 128, "top_k": 2}, _mk_fp8_fmoe_unrouted, ()))

        def _mk_fp8_fmoe_zipf():
            torch.manual_seed(20261265)
            dt = torch.float8_e4m3fnuz
            fmax = torch.finfo(dt).max
            T, H, I, E, K = 32, 256, 128, 32, 4
            h_bf = torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.03
            hb = h_bf.float().view(T, H // 128, 128)
            hs = hb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / fmax
            hq = (hb / hs).clamp(-fmax, fmax).to(dt).view(T, H)
            w1f = torch.randn(E, 2 * I, H, dtype=torch.float32, device=device)
            w1b = w1f.view(E, (2 * I) // 128, 128, H // 128, 128)
            w1s = w1b.abs().amax(dim=(2, 4), keepdim=True).clamp(min=1e-12) / fmax
            w1q = (w1b / w1s).clamp(-fmax, fmax).to(dt).view(E, 2 * I, H)
            w2f = torch.randn(E, H, I, dtype=torch.float32, device=device)
            w2b = w2f.view(E, H // 128, 128, I // 128, 128)
            w2s = w2b.abs().amax(dim=(2, 4), keepdim=True).clamp(min=1e-12) / fmax
            w2q = (w2b / w2s).clamp(-fmax, fmax).to(dt).view(E, H, I)
            rows = build_zipfian_topk_ids(T, E, K, alpha=1.30, seed=20261265, empty_expert_fraction=0.25)
            ti = torch.tensor(rows, dtype=torch.int32, device=device)
            tw = torch.softmax(torch.randn(T, K, device=device), dim=-1).to(torch.float32)
            return {
                "hidden_states": hq,
                "w1": w1q,
                "w2": w2q,
                "topk_weights": tw,
                "topk_ids": ti,
                "a_scale": hs.squeeze(-1).to(torch.float32),
                "fc1_scale": w1s.squeeze(2).squeeze(-1).to(torch.float32),
                "fc2_scale": w2s.squeeze(2).squeeze(-1).to(torch.float32),
            }

        corners.append(("zipf_a1p30_hot_empty_e32", {"num_experts": 32, "intermediate_size": 128, "top_k": 4}, _mk_fp8_fmoe_zipf, ()))
    elif op_name == "glm53_prefill_dense" and hasattr(torch, "float8_e4m3fn"):
        def _mk_glm53_unaligned():
            torch.manual_seed(20261250)
            T, O, K = 37, 263, 256
            x = (torch.randn(T, K, dtype=torch.float32, device=device) * 0.5).to(torch.bfloat16)
            wf = torch.randn(O, K, dtype=torch.float32, device=device) * 0.25
            wf[:16] *= 2.0 ** -7  # include FP8 subnormals
            w_u8 = wf.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
            ws = torch.rand(((O + 127) // 128, K // 128), dtype=torch.float32, device=device) * 0.03 + 0.005
            return {"x": x, "w_u8": w_u8, "w_scale": ws}
        corners.append(("unaligned_O263_subnormal_fp8", {"out_features": 263, "in_features": 256}, _mk_glm53_unaligned, ("aten::mm",)))
    elif op_name == "unified_attention":
        def _mk_uattn_mixed():
            torch.manual_seed(20261251)
            # Mix causal prefill (q_len==kv_len==19), empty seq (q_len==0), and non-causal decode (q_len=1, kv_len=35)
            # with non-power-of-2 head_size=72 and shuffled physical KV blocks.
            q_lens = [19, 0, 1]
            k_lens = [19, 5, 35]
            hq, hkv, hd, bs = 8, 2, 72, 16
            n_seqs = 3
            max_blks = 4
            num_blocks = 20
            perm = torch.randperm(num_blocks, dtype=torch.int32, device=device)
            bt = perm[: n_seqs * max_blks].reshape(n_seqs, max_blks)
            cu_q = torch.tensor([0, 19, 19, 20], dtype=torch.int32, device=device)
            seq_k = torch.tensor(k_lens, dtype=torch.int32, device=device)
            return {
                "q": torch.randn(sum(q_lens), hq, hd, dtype=torch.bfloat16, device=device),
                "k_cache": torch.randn(num_blocks, bs, hkv, hd, dtype=torch.bfloat16, device=device),
                "v_cache": torch.randn(num_blocks, bs, hkv, hd, dtype=torch.bfloat16, device=device),
                "cu_seqlens_q": cu_q,
                "seqused_k": seq_k,
                "block_table": bt,
            }
        corners.append(("mixed_causal_empty_decode_hd72_shuffled", {}, _mk_uattn_mixed, ("aten::scaled_dot_product_attention",)))
    elif op_name == "chunk_delta_rule_output":
        def _mk_cdro_tail():
            torch.manual_seed(20261252)
            B, T, HQ, HV, K, V, CS = 2, 71, 2, 4, 128, 128, 64
            nc = (T + CS - 1) // CS
            return {
                "q": torch.randn(B, T, HQ, K, dtype=torch.bfloat16, device=device) * 0.05,
                "k": torch.randn(B, T, HQ, K, dtype=torch.bfloat16, device=device) * 0.05,
                "v": torch.randn(B, T, HV, V, dtype=torch.bfloat16, device=device) * 0.05,
                "h": torch.randn(B, nc, HV, K, V, dtype=torch.bfloat16, device=device) * 0.05,
                "g": -torch.rand(B, T, HV, dtype=torch.float32, device=device),
            }
        corners.append(("tail_T71_custom_scale_nonmono_g", {"chunk_size": 64, "scale": 0.25}, _mk_cdro_tail, ("aten::bmm",)))
    elif op_name == "chunk_gated_delta_rule_state":
        def _mk_cgdrs_tail():
            torch.manual_seed(20261253)
            B, T, HK, HV, K, V, S = 2, 69, 2, 4, 128, 128, 4
            return {
                "k": torch.randn(B, T, HK, K, dtype=torch.bfloat16, device=device) * 0.02,
                "w": torch.randn(B, T, HV, K, dtype=torch.bfloat16, device=device) * 0.02,
                "u": torch.randn(B, T, HV, V, dtype=torch.bfloat16, device=device) * 0.02,
                "g": -torch.rand(B, T, HV, dtype=torch.float32, device=device),
                "initial_state": torch.randn(S, HV, K, V, dtype=torch.float32, device=device) * 0.05,
                "initial_state_indices": torch.tensor([3, 1], dtype=torch.int32, device=device),
            }
        corners.append(("tail_T69_sparse_state_indices", {"chunk_size": 64}, _mk_cgdrs_tail, ("aten::bmm",)))
    return corners


def run_corner_checks(prob: dict, mod, device: str = "cuda") -> tuple[bool, str]:
    """Verify parameter corner correctness and block Triton candidates that silently fall back to PyTorch eager."""
    import torch

    op_name = os.path.basename(os.path.normpath(prob.get("problem_dir", "")))
    corners = _corner_specs_for_operator(op_name, device)
    if not corners:
        return True, ""

    is_triton_cand = module_has_triton_jit(mod)
    atol, rtol = prob["atol"], prob["rtol"]

    for label, init_kw, mk_inputs, banned_aten in corners:
        try:
            ref_m = prob["ref_cls"](**init_kw).eval()
            cand_fn = make_runner(mod, init_kw)
            inp_ref = mk_inputs()
            inp_cand = mk_inputs()
            with torch.no_grad():
                want = [t.detach().cpu() for t in as_tuple(ref_m(**inp_ref))]
                if is_triton_cand and banned_aten:
                    # Warm once so JIT compile ops don't pollute CPU ATen trace.
                    _ = as_tuple(cand_fn(**inp_cand))
                    inp_cand2 = mk_inputs()
                    from torch.profiler import ProfilerActivity, profile
                    with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
                        got = [t.detach().clone() for t in as_tuple(cand_fn(**inp_cand2))]
                    hit_ops = sorted({
                        ev.key for ev in prof.key_averages()
                        if ev.key in banned_aten and getattr(ev, "count", 0) > 0
                    })
                    if hit_ops:
                        return (
                            False,
                            f"corner_check[{op_name}:{label}]: Triton candidate fell back to slow PyTorch eager ({', '.join(hit_ops)}) on kwargs {init_kw}",
                        )
                else:
                    got = [t.detach().clone() for t in as_tuple(cand_fn(**inp_cand))]
            if len(got) != len(want):
                return False, f"corner_check[{op_name}:{label}]: returned {len(got)} outputs, expected {len(want)}"
            errs = compare_output_list(f"corner[{label}]", got, want, atol, rtol)
            if errs:
                return False, f"corner_check[{op_name}:{label}]: {' | '.join(errs)}"
        except Exception as exc:
            return False, f"corner_check[{op_name}:{label}] raised {type(exc).__name__}: {exc}"
    return True, ""


def sample_oracle_outputs(ref_list, out_list, max_points: int = ORACLE_POINTS) -> tuple[list[float], list[float | None], int]:
    """Sample finite (expected, got) pairs proportionally across ALL output tensors in RFC-8259 JSON form.

    Returns ``(expected_samples, output_samples, inf_mismatch_count)``.
    - Samples across every floating-point output tensor (e.g. both ``final_state`` and ``out`` in
      ``gated_delta_rule_update``, both ``k`` and ``q`` in ``mrope``), falling back to integer/bool
      outputs when an operator returns only discrete tensors (e.g. ``moe_align_block_size``).
    - Tracks exact ``+inf`` / ``-inf`` mask mismatches across all outputs (``inf_mismatch_count``) and
      samples finite positions so masked-logit operators (``topk_filter``) never emit invalid JSON ``-Infinity``.
    """
    import torch

    if not ref_list or len(ref_list) != len(out_list):
        return [], [], 0

    float_pairs = []
    discrete_pairs = []
    inf_bad_total = 0
    nan_bad_total = 0
    fp8_specs = _fp8_dtype_spec_map()

    for ref_t, out_t in zip(ref_list, out_list):
        if not (torch.is_tensor(ref_t) and torch.is_tensor(out_t)):
            continue
        if ref_t.numel() == 0 or ref_t.shape != out_t.shape:
            continue
        is_fp8 = ref_t.dtype in fp8_specs or out_t.dtype in fp8_specs
        is_float = is_fp8 or ref_t.is_floating_point() or out_t.is_floating_point()
        dt_low = str(ref_t.dtype).lower()
        is_high_prec = ("float32" in dt_low or "float64" in dt_low or dt_low in ("torch.float", "torch.double", "float", "double")) and not is_fp8
        scale_thresh = 64.0 if is_high_prec else 1.0
        n_el = int(ref_t.numel())
        if n_el > 4 * 1024 * 1024:
            dev_s = out_t.device if out_t.is_cuda else torch.device("cpu")
            r_1d = ref_t.detach().reshape(-1)
            o_1d = out_t.detach().reshape(-1)
            chunk_s = 16 * 1024 * 1024
            rmax_big = 0.0
            for st in range(0, n_el, chunk_s):
                en = min(st + chunk_s, n_el)
                rc = r_1d[st:en].to(device=dev_s, dtype=torch.float32)
                oc = o_1d[st:en].to(device=dev_s, dtype=torch.float32)
                gn = torch.isnan(oc)
                wn = torch.isnan(rc)
                nmm = gn != wn
                if is_fp8 and ref_t.dtype in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e4m3fnuz", None)):
                    cliff = 416.0 if ref_t.dtype == getattr(torch, "float8_e4m3fn", None) else 224.0
                    fside = torch.where(wn, oc.abs(), rc.abs())
                    ill = nmm & ~(fside >= cliff)
                else:
                    ill = nmm
                nan_bad_total += int(ill.sum().item())
                imm = (torch.isposinf(oc) != torch.isposinf(rc)) | (torch.isneginf(oc) != torch.isneginf(rc))
                inf_bad_total += int(imm.sum().item())
                if is_float:
                    bf = torch.isfinite(rc) & torch.isfinite(oc)
                    if bool(bf.any().item()):
                        cm = float(torch.where(bf, rc.abs(), torch.zeros_like(rc)).max().item())
                        if cm > rmax_big:
                            rmax_big = cm
            pre_step = max(1, n_el // max(max_points * 8, 8192))
            r_f = r_1d[::pre_step].to(device="cpu", dtype=torch.float32)
            o_f = o_1d[::pre_step].to(device="cpu", dtype=torch.float32)
            both_finite = torch.isfinite(r_f) & torch.isfinite(o_f)
            if is_float and rmax_big > scale_thresh:
                div = power_of_two_fullscale_divisor(rmax_big, dt_low)
                if div > 1.0:
                    r_f = r_f / div
                    o_f = o_f / div
        else:
            r_f = ref_t.detach().to(device="cpu", dtype=torch.float32).flatten()
            o_f = out_t.detach().to(device="cpu", dtype=torch.float32).flatten()
            g_nan = torch.isnan(o_f)
            w_nan = torch.isnan(r_f)
            nan_mm = g_nan != w_nan
            if is_fp8 and ref_t.dtype in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e4m3fnuz", None)):
                cliff = 416.0 if ref_t.dtype == getattr(torch, "float8_e4m3fn", None) else 224.0
                fside = torch.where(w_nan, o_f.abs(), r_f.abs())
                illegal_nan = nan_mm & ~(fside >= cliff)
            else:
                illegal_nan = nan_mm
            nan_cnt = int(illegal_nan.sum().item())
            nan_bad_total += nan_cnt
            inf_mm = (torch.isposinf(o_f) != torch.isposinf(r_f)) | (torch.isneginf(o_f) != torch.isneginf(r_f))
            inf_bad_total += int(inf_mm.sum().item())
            both_finite = torch.isfinite(r_f) & torch.isfinite(o_f)
            if is_float and bool(both_finite.any().item()):
                rmax = float(r_f[both_finite].abs().max().item())
                if rmax > scale_thresh:
                    div = power_of_two_fullscale_divisor(rmax, dt_low)
                    if div > 1.0:
                        r_f = r_f / div
                        o_f = o_f / div
        pair_item = (r_f, o_f, both_finite)
        if is_float:
            float_pairs.append(pair_item)
        else:
            discrete_pairs.append(pair_item)

    selected = float_pairs if float_pairs else discrete_pairs
    if not selected:
        return [], [], inf_bad_total

    per_tensor = max(64, max_points // len(selected))
    e_all: list[float] = []
    g_all: list[float | None] = []
    for r_f, o_f, both_finite in selected:
        idx = torch.nonzero(both_finite).flatten()
        if idx.numel() == 0:
            continue
        step = max(1, int(idx.numel()) // per_tensor)
        sel = idx[::step][:per_tensor]
        r_sub = r_f[sel].tolist()
        o_sub = o_f[sel].tolist()
        for rv, ov in zip(r_sub, o_sub):
            e_all.append(float(rv))
            if ov != ov or ov in (float("inf"), float("-inf")):
                g_all.append(None)
            else:
                g_all.append(float(ov))

    if nan_bad_total > 0 and all(x is not None for x in g_all):
        e_all.append(0.0)
        g_all.append(None)
    elif not e_all and inf_bad_total > 0:
        e_all.append(0.0)
        g_all.append(0.0)

    return e_all[:max_points], g_all[:max_points], inf_bad_total


def sample_oracle_pair(ref_t, out_t):
    e_s, g_s, _ = sample_oracle_outputs([ref_t], [out_t])
    return e_s, g_s


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["compile", "reference", "reference-multi", "check", "check-multi", "bench", "bench-multi", "profile", "inspect", "resident"])
    ap.add_argument("--problem-dir", required=True)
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
    ap.add_argument("--workload-profile", choices=["standard", "skew"], default="standard", help="Routing/seqlens distribution profile.")
    ap.add_argument("--zipf-alpha", type=float, default=1.3, help="Zipfian skew exponent alpha in [1.1, 1.5].")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.cache_dir:
        os.environ["TRITON_CACHE_DIR"] = os.path.join(args.cache_dir, "triton")
    elif args.source and os.path.exists(args.source):
        with open(args.source, "rb") as _f:
            _tag = hashlib.sha256(_f.read()).hexdigest()[:16]
        os.environ["TRITON_CACHE_DIR"] = os.path.join("/tmp", "karsi-triton-off-" + _tag)
    os.environ.setdefault("TRITON_DISABLE_LINE_INFO", "1")

    import torch

    if not torch.cuda.is_available():
        die("no GPU visible to torch", 2)

    _EVENT = torch.cuda.Event
    _RECORD = torch.cuda.Event.record
    _ELAPSED = torch.cuda.Event.elapsed_time
    _EV_SYNC = torch.cuda.Event.synchronize
    _SYNC = torch.cuda.synchronize
    DEVICE = "cuda"

    def load_problem():
        pdir = args.problem_dir
        with open(os.path.join(pdir, "shapes.json")) as f:
            shapes = json.load(f)
        with open(os.path.join(pdir, "metadata.json")) as f:
            meta = json.load(f)
        roof_path = os.path.join(pdir, "roofline.json")
        roof = json.load(open(roof_path)) if os.path.exists(roof_path) else {"shapes": {}}
        sids = sorted(shapes.keys(), key=lambda s: (0, int(s)) if s.isdigit() else (1, s))
        ref_mod = _load_py(os.path.join(pdir, "reference.py"), "karsi_off_ref")
        inp_mod = _load_py(os.path.join(pdir, "input.py"), "karsi_off_inp")
        dt = str(meta.get("dtype") or "bfloat16").lower()
        atol, rtol = (1e-4, 1e-4) if ("32" in dt and "fp32" in dt or dt == "float32") else (1e-2, 1e-2)
        return {
            "problem_dir": pdir,
            "shapes": shapes,
            "sids": sids,
            "meta": meta,
            "roof": roof,
            "ref_cls": ref_mod.Model,
            "make_inputs": getattr(inp_mod, "_make_inputs"),
            "atol": atol,
            "rtol": rtol,
        }

    def _sid_for_case(prob, case):
        sids = prob["sids"]
        if case < 1 or case > len(sids):
            die(f"case {case} out of range 1..{len(sids)}", 2)
        return sids[case - 1]

    def _apply_official_skew_override(prob, init_kw, inputs, seed, profile="standard", alpha=1.3):
        if profile != "skew":
            return inputs
        op_name = os.path.basename(os.path.normpath(prob.get("problem_dir", "")))
        if op_name in ("moe_align_block_size", "moe_count_and_sort", "fused_moe", "fp8_blockscale_fused_moe", "ds_fp8_block_scale_moe_h7168"):
            tid = inputs.get("topk_ids")
            if torch.is_tensor(tid) and tid.ndim == 2:
                num_experts = int(init_kw.get("num_experts") or init_kw.get("E") or (inputs["w1"].shape[0] if torch.is_tensor(inputs.get("w1")) and inputs["w1"].ndim >= 1 else 256))
                rows = build_zipfian_topk_ids(int(tid.shape[0]), num_experts, int(tid.shape[1]), alpha=float(alpha), seed=int(seed), empty_expert_fraction=0.25)
                inputs["topk_ids"] = torch.tensor(rows, dtype=tid.dtype, device=tid.device)
        elif op_name == "moe_topk_gating_softmax":
            go = inputs.get("gating_output")
            if torch.is_tensor(go) and go.ndim == 2:
                top_k = int(init_kw.get("top_k") or 8)
                lrows = build_zipfian_gating_logits(int(go.shape[0]), int(go.shape[1]), min(top_k, int(go.shape[1])), alpha=float(alpha), seed=int(seed), empty_expert_fraction=0.25)
                inputs["gating_output"] = torch.tensor(lrows, dtype=go.dtype, device=go.device)
        elif op_name in ("mla_decode_attention", "paged_attention_decode"):
            sl = inputs.get("seq_lens")
            if torch.is_tensor(sl) and sl.ndim == 1 and int(sl.numel()) >= 2:
                import random

                n_seqs = int(sl.numel())
                budget = int(sl.sum().item())
                if op_name == "mla_decode_attention" and torch.is_tensor(inputs.get("kv_cache")):
                    budget = min(budget, int(inputs["kv_cache"].shape[0]))
                bt = inputs.get("block_tables")
                vc = inputs.get("v_cache")
                kc = inputs.get("k_cache")
                block_size = int(init_kw.get("block_size") or 0)
                if block_size <= 0:
                    if torch.is_tensor(vc) and vc.ndim >= 4:
                        block_size = int(vc.shape[-1])
                    elif torch.is_tensor(kc) and kc.ndim >= 5:
                        block_size = int(kc.shape[3])
                    elif torch.is_tensor(kc) and kc.ndim >= 4:
                        block_size = int(kc.shape[1])
                    else:
                        block_size = 16
                row_cap = None
                if op_name == "paged_attention_decode" and torch.is_tensor(bt) and bt.ndim == 2 and int(bt.shape[0]) == n_seqs:
                    max_blks = int(bt.shape[1])
                    row_cap = max_blks * max(1, block_size)
                    budget = min(budget, n_seqs * row_cap)
                if budget >= n_seqs:
                    lens = build_extreme_ragged_seqlens(
                        n_seqs,
                        budget,
                        seed=int(seed),
                        include_empty=(op_name == "paged_attention_decode"),
                        hot_share=0.75,
                    )
                    if row_cap is not None and row_cap > 0:
                        lens = [min(int(x), row_cap) for x in lens]
                        excess = budget - sum(lens)
                        if excess > 0:
                            keep_zero = next((i for i, v in enumerate(lens) if v == 0), None) if budget <= (n_seqs - 1) * row_cap else None
                            fill_order = sorted(
                                [i for i in range(n_seqs) if i != keep_zero],
                                key=lambda i: (-lens[i], i),
                            )
                            for i in fill_order:
                                if excess <= 0:
                                    break
                                add = min(excess, row_cap - lens[i])
                                lens[i] += add
                                excess -= add
                            if excess > 0 and keep_zero is not None:
                                add = min(excess, row_cap - lens[keep_zero])
                                lens[keep_zero] += add
                                excess -= add
                    inputs["seq_lens"] = torch.tensor(lens, dtype=sl.dtype, device=sl.device)
                    if op_name == "paged_attention_decode" and torch.is_tensor(bt) and bt.ndim == 2 and int(bt.shape[0]) == n_seqs:
                        num_blocks = 0
                        if torch.is_tensor(vc) and vc.ndim >= 1:
                            num_blocks = int(vc.shape[0])
                        elif torch.is_tensor(kc) and kc.ndim >= 1:
                            num_blocks = int(kc.shape[0])
                        else:
                            num_blocks = max(1, int(bt.max().item()) + 1) if bt.numel() > 0 else 1
                        if num_blocks > 0:
                            bt_new = bt.clone()
                            rng = random.Random(int(seed) + 9973)
                            for r in range(n_seqs):
                                need_b = (lens[r] + block_size - 1) // block_size if lens[r] > 0 else 0
                                row_vals = [int(v) for v in bt_new[r].tolist()]
                                seen_row = set()
                                valid_existing = {v for v in row_vals[:need_b] if 0 <= v < num_blocks}
                                pool = [p for p in range(num_blocks) if p not in valid_existing]
                                rng.shuffle(pool)
                                p_idx = 0
                                for c_idx in range(need_b):
                                    cur = row_vals[c_idx]
                                    if 0 <= cur < num_blocks and cur not in seen_row:
                                        seen_row.add(cur)
                                    elif p_idx < len(pool):
                                        nxt = pool[p_idx]
                                        p_idx += 1
                                        bt_new[r, c_idx] = nxt
                                        seen_row.add(nxt)
                                    elif not (0 <= cur < num_blocks):
                                        bt_new[r, c_idx] = rng.randrange(num_blocks)
                            inputs["block_tables"] = bt_new
        return inputs

    def _run_official_graph_capture_gate(prob, mod, case, init_kw, inputs_a, inputs_b, allowed_alias=()):
        fn = make_runner(mod, init_kw)
        def _cmp(label, got_t, want_t):
            return compare_tensors(f"case{case}.{label}", got_t, want_t, prob["atol"], prob["rtol"])
        return check_graph_capture(
            fn,
            inputs_a,
            compare_fn=_cmp,
            mutate_inputs=inputs_b,
            allowed_alias_indices=allowed_alias,
            as_tuple_fn=as_tuple,
            warmup=2,
            replay_rounds=2,
            require_cuda=True,
        )

    def build_single_input(prob, case, seed, workload_profile=None, zipf_alpha=None):
        prof = workload_profile or args.workload_profile
        alpha = float(args.zipf_alpha if zipf_alpha is None else zipf_alpha)
        sid = _sid_for_case(prob, case)
        spec = prob["shapes"][sid]
        init_kw = spec.get("init_kwargs") or {}
        inp_kw = spec.get("input_kwargs") or {}
        try:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            inputs_a = prob["make_inputs"](**inp_kw)
            _apply_official_skew_override(prob, init_kw, inputs_a, seed, profile=prof, alpha=alpha)
        except Exception as exc:
            is_oom, _, oom_msg = classify_oom_exc(exc, "inputs")
            if is_oom:
                die(oom_msg)
            raise
        return sid, init_kw, inputs_a

    def build_inputs(prob, case, seed, workload_profile=None, zipf_alpha=None):
        prof = workload_profile or args.workload_profile
        alpha = float(args.zipf_alpha if zipf_alpha is None else zipf_alpha)
        sid = _sid_for_case(prob, case)
        spec = prob["shapes"][sid]
        init_kw = spec.get("init_kwargs") or {}
        inp_kw = spec.get("input_kwargs") or {}
        try:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            inputs_a = prob["make_inputs"](**inp_kw)
            _apply_official_skew_override(prob, init_kw, inputs_a, seed, profile=prof, alpha=alpha)
            qb = int(os.environ.get("KARSI_QUERY_B_SEED_OFFSET", "7919"))
            torch.manual_seed(seed + qb)
            torch.cuda.manual_seed_all(seed + qb)
            inputs_b = prob["make_inputs"](**inp_kw)
            _apply_official_skew_override(prob, init_kw, inputs_b, seed + qb, profile=prof, alpha=alpha)
        except Exception as exc:
            is_oom, _, oom_msg = classify_oom_exc(exc, "inputs")
            if is_oom:
                die(oom_msg)
            raise
        return sid, init_kw, inputs_a, inputs_b

    def load_candidate_mod(path):
        with open(path, "rb") as fh:
            tag = hashlib.sha256(fh.read()).hexdigest()[:12]
        return _load_py(path, "karsi_off_cand_" + tag)

    def case_list():
        if args.cases:
            return [int(c) for c in args.cases.split(",") if c.strip()]
        return [args.case]

    def checksum(t):
        if not torch.is_tensor(t):
            return 0.0
        flat = t.flatten()
        if flat.numel() == 0:
            return 0.0
        step = max(1, flat.numel() // 65536)
        return float(flat[::step].float().sum())

    def _ensure_clean_flush_pair(flush_buf_or_pair, default_bytes: int):
        if isinstance(flush_buf_or_pair, tuple) and len(flush_buf_or_pair) == 2 and flush_buf_or_pair[0] is not None:
            return flush_buf_or_pair
        if flush_buf_or_pair is not None and torch.is_tensor(flush_buf_or_pair):
            sink = torch.empty((), dtype=torch.float32, device=DEVICE)
            return flush_buf_or_pair, sink
        return alloc_clean_l2_flush(max(int(default_bytes), 4096), device=DEVICE, torch_mod=torch)

    def _bench_one(prob, mod, case, seed, samples, flush_buf, timing_mode="cold", cached_io=None, cached_replay=None, cached_warm=None, lazy_warm_fn=None, lazy_replay_fn=None):
        if cached_io is not None:
            _, init_kw, inputs_a, inputs_b = cached_io
        else:
            _, init_kw, inputs_a, inputs_b = build_inputs(prob, case, seed)
        warm_mut_err = []
        if lazy_warm_fn is not None:
            inputs_warm, warm_chk, _, ReleaseWarm = lazy_warm_fn()
        elif cached_warm is not None:
            inputs_warm, warm_chk, ReleaseWarm = cached_warm, None, False
        else:
            wup_offset = int(os.environ.get("KARSI_WARMUP_SEED_OFFSET", "31337"))
            _, _, inputs_warm = build_single_input(prob, case, seed + wup_offset)
            warm_chk, ReleaseWarm = None, True
        fn = make_runner(mod, init_kw)
        cold = timing_mode == "cold"
        f_buf, f_sink = _ensure_clean_flush_pair(flush_buf, args.flush_bytes)
        gpu_times = []
        rep_errs = []
        with torch.no_grad():
            # Warmup #1 runs untimed so Triton/PyTorch first-call JIT compilation never inflates
            # the GPU execution duration estimate below.
            fn(**inputs_warm)
            _SYNC()
            ew0, ew1 = _EVENT(enable_timing=True), _EVENT(enable_timing=True)
            _RECORD(ew0)
            fn(**inputs_warm)
            _RECORD(ew1)
            _SYNC()
            warm_gpu_us = float(_ELAPSED(ew0, ew1)) * 1000.0
            if warm_gpu_us >= 50_000.0:
                extra_warmups = 0
                eff_samples = min(samples, 2) if samples >= 2 else samples
            elif warm_gpu_us >= 15_000.0:
                extra_warmups = 0
                eff_samples = min(samples, 4) if samples >= 2 else samples
            else:
                extra_warmups = 1
                eff_samples = samples
            for _ in range(extra_warmups):
                fn(**inputs_warm)
            _SYNC()
            if warm_chk is not None:
                wmut = [k for k in warm_chk if checksum(inputs_warm[k]) != warm_chk[k]]
                if wmut:
                    warm_mut_err = wmut
            if ReleaseWarm:
                del inputs_warm
                if warm_chk is not None:
                    torch.cuda.empty_cache()
            # Pre-allocate all timing events BEFORE the 200ms steady preload so zero host
            # allocation gap sits between preload completion and timed stream enqueue.
            event_pairs = [(_EVENT(enable_timing=True), _EVENT(enable_timing=True)) for _ in range(eff_samples)]
            preload_gpu_steady(
                f_buf,
                f_sink,
                rewarm_fn=(None if cold else (lambda: fn(**inputs_a))),
                sync_fn=_SYNC,
                torch_mod=torch,
            )
            host_call_us = []
            for s, (e0, e1) in enumerate(event_pairs):
                inp = inputs_a if s % 2 == 0 else inputs_b
                if cold:
                    # Enqueue zero-dirty read-only reduction L2 eviction without inner host syncs.
                    flush_l2_readonly(f_buf, f_sink, torch_mod=torch)
                else:
                    queue_stream_busy_guard(torch_mod=torch)
                _RECORD(e0)
                ht0 = time.perf_counter()
                fn(**inp)
                host_call_us.append((time.perf_counter() - ht0) * 1e6)
                _RECORD(e1)
            _SYNC()
            for e0, e1 in event_pairs:
                gpu_times.append(float(_ELAPSED(e0, e1)) * 1000.0)
            gpu_med = exact_median_us(gpu_times)
            sync_wall_med = measure_synchronized_wall_us(
                lambda: fn(**inputs_a),
                cold=cold,
                flush_buf=f_buf,
                sink=f_sink,
                reps=min(eff_samples, 3),
                est_gpu_us=gpu_med,
                sync_fn=_SYNC,
                torch_mod=torch,
            )
            wall_med = max(float(sync_wall_med), float(gpu_med), exact_median_us(host_call_us))

            # Untimed post-benchmark replay check with fresh offset seed (inside same timing process).
            rep_chk, release_rep = None, False
            if lazy_replay_fn is not None:
                rep_inputs, want_rep, rep_chk, release_rep = lazy_replay_fn()
            elif cached_replay is not None:
                rep_inputs, want_rep = cached_replay
            else:
                rep_seed = seed + int(os.environ.get("KARSI_REPLAY_SEED_OFFSET", "15485863"))
                _, rep_init_kw, rep_inputs = build_single_input(prob, case, rep_seed)

                def _compute_replay_ref():
                    rep_ref = prob["ref_cls"](**rep_init_kw).eval()
                    return [t.detach().cpu() for t in as_tuple(rep_ref(**rep_inputs))]

                want_rep, _ = load_or_cache_replay_outputs(args.problem_dir, case, rep_seed, _compute_replay_ref, profile_suffix=profile_ref_suffix(args.workload_profile, args.zipf_alpha))
                release_rep = True
            got_rep = list(as_tuple(fn(**rep_inputs)))
            _SYNC()
            if len(got_rep) != len(want_rep):
                rep_errs.append(f"case{case}[replay]: returned {len(got_rep)} outputs, expected {len(want_rep)}")
            else:
                rep_errs.extend(compare_output_list(f"case{case}[replay]", got_rep, want_rep, prob["atol"], prob["rtol"]))
            del got_rep
            if rep_chk is not None:
                rmut = [k for k in rep_chk if checksum(rep_inputs[k]) != rep_chk[k]]
                if rmut or warm_mut_err:
                    warm_mut_err = list(warm_mut_err) + rmut
            if release_rep:
                del rep_inputs
                if rep_chk is not None:
                    torch.cuda.empty_cache()
            if warm_mut_err:
                rep_errs.append(f"mutated read-only input(s) during benchmark: {sorted(set(warm_mut_err))}")
        return gpu_times, rep_errs, wall_med

    def cmd_compile(prob):
        with open(args.source) as f:
            src = f.read()
        mod = load_candidate_mod(args.source)
        for case in case_list():
            sid = _sid_for_case(prob, case)
            spec = prob["shapes"][sid]
            init_kw = spec.get("init_kwargs") or {}
            inp_kw = spec.get("input_kwargs") or {}
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            inputs_a = prob["make_inputs"](**inp_kw)
            fn = make_runner(mod, init_kw)
            with torch.no_grad():
                outs = as_tuple(fn(**inputs_a))
            _SYNC()
            del outs, inputs_a
            torch.cuda.empty_cache()
        bins = kernel_binaries()
        meta = extract_triton_compile_metadata(mod)
        doc = {
            "host_ast_sha256": hashlib.sha256(normalized_ast(src).encode()).hexdigest(),
            "kernels": sorted(h for _, h in bins),
            **meta,
        }
        with open(args.artifact, "w") as f:
            json.dump(doc, f, sort_keys=True)
        sys.stderr.write(f"compiled {len(bins)} kernel binaries for cases {case_list()} meta={meta}\n")

    _ref_alias_cache = {}

    def get_ref_allowed_aliases(prob, case: int, init_kw: dict, sample_inputs: dict) -> frozenset[int]:
        key = (case, tuple(sorted((k, v is not None) for k, v in sample_inputs.items())))
        cached = _ref_alias_cache.get(key)
        if cached is not None:
            return cached
        ref_m = prob["ref_cls"](**init_kw).eval()
        with torch.no_grad():
            ref_raw = as_tuple(ref_m(**sample_inputs))
            _SYNC()
            allowed = frozenset(detect_overlapping_output_indices(ref_raw, sample_inputs))
            del ref_raw
        _ref_alias_cache[key] = allowed
        return allowed

    def cmd_reference(prob):
        _, init_kw, inputs_a, inputs_b = build_inputs(prob, args.case, args.seed)
        ref_m = prob["ref_cls"](**init_kw).eval()
        try:
            with torch.no_grad():
                raw_a = as_tuple(ref_m(**inputs_a))
                allowed_a = sorted(detect_overlapping_output_indices(raw_a, inputs_a))
                outs_a = [t.detach().cpu() for t in raw_a]
                del raw_a
                raw_b = as_tuple(ref_m(**inputs_b))
                allowed_b = sorted(detect_overlapping_output_indices(raw_b, inputs_b))
                outs_b = [t.detach().cpu() for t in raw_b]
                del raw_b
        except Exception as exc:
            is_oom, _, oom_msg = classify_oom_exc(exc, "reference")
            if is_oom:
                die(oom_msg)
            raise
        torch.save({"A": outs_a, "B": outs_b, "allowed_alias_a": allowed_a, "allowed_alias_b": allowed_b}, args.out)

    def cmd_reference_multi(prob):
        cases = case_list()
        if not args.ref_dir:
            die("--ref-dir is required for reference-multi", 2)
        os.makedirs(args.ref_dir, exist_ok=True)
        psuf = profile_ref_suffix(args.workload_profile, args.zipf_alpha)
        for case in cases:
            c_seed = args.seed + case
            out_path = os.path.join(args.ref_dir, f"ref_case_{case}_{args.mode}_seed_{c_seed}{psuf}.bin")
            if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                continue
            _, init_kw, inputs_a, inputs_b = build_inputs(prob, case, c_seed)
            ref_m = prob["ref_cls"](**init_kw).eval()
            try:
                with torch.no_grad():
                    raw_a = as_tuple(ref_m(**inputs_a))
                    allowed_a = sorted(detect_overlapping_output_indices(raw_a, inputs_a))
                    outs_a = [t.detach().cpu() for t in raw_a]
                    del raw_a
                    raw_b = as_tuple(ref_m(**inputs_b))
                    allowed_b = sorted(detect_overlapping_output_indices(raw_b, inputs_b))
                    outs_b = [t.detach().cpu() for t in raw_b]
                    del raw_b
            except Exception as exc:
                is_oom, _, oom_msg = classify_oom_exc(exc, "reference")
                if is_oom:
                    die(oom_msg)
                raise
            tmp_path = f"{out_path}.{os.getpid()}.tmp"
            torch.save({"A": outs_a, "B": outs_b, "allowed_alias_a": allowed_a, "allowed_alias_b": allowed_b}, tmp_path)
            os.replace(tmp_path, out_path)
            del inputs_a, inputs_b

    def _check_one(prob, mod, case, seed, ref, oracle_path):
        _, init_kw, inputs_a, inputs_b = build_inputs(prob, case, seed)
        fn = make_runner(mod, init_kw)
        saved_a = {k: checksum(v) for k, v in inputs_a.items() if torch.is_tensor(v)}
        saved_b = {k: checksum(v) for k, v in inputs_b.items() if torch.is_tensor(v)}
        out_layouts = prob.get("meta", {}).get("output_layouts") or ()
        allowed_a = ref.get("allowed_alias_a")
        if allowed_a is None:
            allowed_a = get_ref_allowed_aliases(prob, case, init_kw, inputs_a)
        allowed_b = ref.get("allowed_alias_b")
        if allowed_b is None:
            allowed_b = get_ref_allowed_aliases(prob, case, init_kw, inputs_b)
        errors = []
        n_out = len(ref["A"])
        e_s, g_s, inf_bad_a = [], [], 0
        eb_s, gb_s, inf_bad_b = [], [], 0
        mut = []
        with torch.no_grad():
            raw_a = as_tuple(fn(**inputs_a))
            _SYNC()
            integ_a = check_raw_outputs_integrity(raw_a, inputs_a, out_layouts, allowed_a)
            if integ_a:
                errors.append(f"case{case}[A]: {integ_a}")
            outs_a = [t.clone() for t in raw_a]
            del raw_a
            mut.extend(k for k in saved_a if checksum(inputs_a[k]) != saved_a[k])
            del inputs_a
            if len(outs_a) != n_out:
                errors.append(f"returned {len(outs_a)} outputs on A, expected {n_out}")
            else:
                errors.extend(compare_output_list(f"case{case}[A]", outs_a, ref["A"], prob["atol"], prob["rtol"]))
                if oracle_path:
                    e_s, g_s, inf_bad_a = sample_oracle_outputs(ref["A"], outs_a)
            del outs_a
            torch.cuda.empty_cache()

            raw_b = as_tuple(fn(**inputs_b))
            _SYNC()
            integ_b = check_raw_outputs_integrity(raw_b, inputs_b, out_layouts, allowed_b)
            if integ_b:
                errors.append(f"case{case}[B]: {integ_b}")
            outs_b = [t.clone() for t in raw_b]
            del raw_b
            mut.extend(k for k in saved_b if checksum(inputs_b[k]) != saved_b[k])
            del inputs_b
            if len(outs_b) != n_out:
                errors.append(f"returned {len(outs_b)} outputs on B, expected {n_out}")
            else:
                errors.extend(compare_output_list(f"case{case}[B]", outs_b, ref["B"], prob["atol"], prob["rtol"]))
                if oracle_path:
                    eb_s, gb_s, inf_bad_b = sample_oracle_outputs(ref["B"], outs_b)
            del outs_b
            torch.cuda.empty_cache()
        if mut:
            errors.append(f"mutated read-only input(s): {sorted(set(mut))}")
        if oracle_path and e_s:
            with open(oracle_path, "w") as f:
                json.dump({
                    "expected": e_s,
                    "output": g_s,
                    "expected_b": eb_s,
                    "output_b": gb_s,
                    "mutated_input": bool(mut),
                    "inf_mismatch_count": int(inf_bad_a + inf_bad_b),
                    "config": oracle_config_for_outputs(ref["A"]),
                }, f, allow_nan=False)
        return errors

    def cmd_check(prob):
        ref = torch.load(args.ref)
        mod = load_candidate_mod(args.source)
        errors = _check_one(prob, mod, args.case, args.seed, ref, args.oracle_out)
        if args.check_graph_capture and not errors:
            _, init_kw, ia, ib = build_inputs(prob, args.case, args.seed)
            allowed_a = ref.get("allowed_alias_a") or get_ref_allowed_aliases(prob, args.case, init_kw, ia)
            gc_ok, gc_err, _ = _run_official_graph_capture_gate(prob, mod, args.case, init_kw, ia, ib, allowed_alias=allowed_a)
            if not gc_ok:
                errors.append(gc_err)
        c_ok, c_err = run_corner_checks(prob, mod, DEVICE)
        if not c_ok:
            errors.append(c_err)
        if errors:
            die("check failed: " + " | ".join(errors))

    def cmd_check_multi(prob):
        cases = case_list()
        if not args.ref_dir:
            die("--ref-dir is required for check-multi", 2)
        mod = load_candidate_mod(args.source)
        if args.oracle_dir:
            os.makedirs(args.oracle_dir, exist_ok=True)
        all_errors = []
        psuf = profile_ref_suffix(args.workload_profile, args.zipf_alpha)
        for case in cases:
            case_seed = args.seed + case
            ref_path = os.path.join(args.ref_dir, f"ref_case_{case}_{args.mode}_seed_{case_seed}{psuf}.bin")
            ref = torch.load(ref_path)
            op = os.path.join(args.oracle_dir, f"case_{case}_seed_{case_seed}.oracle.json") if args.oracle_dir else ""
            c_errs = _check_one(prob, mod, case, case_seed, ref, op)
            if args.check_graph_capture and not c_errs:
                _, init_kw, ia, ib = build_inputs(prob, case, case_seed)
                allowed_a = ref.get("allowed_alias_a") or get_ref_allowed_aliases(prob, case, init_kw, ia)
                gc_ok, gc_err, _ = _run_official_graph_capture_gate(prob, mod, case, init_kw, ia, ib, allowed_alias=allowed_a)
                if not gc_ok:
                    c_errs.append(gc_err)
            all_errors.extend(c_errs)
        c_ok, c_err = run_corner_checks(prob, mod, DEVICE)
        if not c_ok:
            all_errors.append(c_err)
        if all_errors:
            die("check-multi failed: " + " | ".join(all_errors))

    def _decorate_bench_entry(entry: dict, times: list[float], wall_med: float, meta: dict, corner_ok: bool, corner_err: str):
        med = float(statistics.median(times))
        entry["samples_us"] = times
        entry["gpu_event_us"] = med
        entry["wall_us"] = wall_med
        entry["corner_checks_passed"] = corner_ok
        if corner_err:
            entry["corner_error"] = corner_err
        entry.update(meta)
        return entry

    def cmd_bench(prob):
        timing_mode = args.timing_mode or "cold"
        mod = load_candidate_mod(args.source)
        c_ok, c_err = run_corner_checks(prob, mod, DEVICE)
        flush = alloc_clean_l2_flush(max(args.flush_bytes, 4096), device=DEVICE, torch_mod=torch)
        times, rep_errs, wall_med = _bench_one(prob, mod, args.case, args.seed, args.samples, flush, timing_mode)
        meta = extract_triton_compile_metadata(mod)
        payload = _decorate_bench_entry({"pre_call_flushes": len(times) if timing_mode == "cold" else 0}, times, wall_med, meta, c_ok, c_err)
        if rep_errs:
            payload["replay_failed"] = True
            payload["replay_error"] = " | ".join(rep_errs)
        print(json.dumps(payload))

    def cmd_bench_multi(prob):
        timing_mode = args.timing_mode or "cold"
        cases = case_list()
        mod = load_candidate_mod(args.source)
        c_ok, c_err = run_corner_checks(prob, mod, DEVICE)
        flush = alloc_clean_l2_flush(max(args.flush_bytes, 4096), device=DEVICE, torch_mod=torch)
        out = {}
        raw_entries = {}
        for case in cases:
            case_seed = args.seed + case
            times, rep_errs, wall_med = _bench_one(prob, mod, case, case_seed, args.samples, flush, timing_mode)
            raw_entries[case] = (times, rep_errs, wall_med)
        meta = extract_triton_compile_metadata(mod)
        for case, (times, rep_errs, wall_med) in raw_entries.items():
            entry = _decorate_bench_entry({"pre_call_flushes": len(times) if timing_mode == "cold" else 0}, times, wall_med, meta, c_ok, c_err)
            if rep_errs:
                entry["replay_failed"] = True
                entry["replay_error"] = " | ".join(rep_errs)
            out[str(case)] = entry
        print(json.dumps({"cases": out}))

    def cmd_profile(prob):
        sid, init_kw, inputs_a = build_single_input(prob, args.case, args.seed)
        mod = load_candidate_mod(args.source)
        fn = make_runner(mod, init_kw)
        vendor_active = os.environ.get("KARSI_VENDOR_PROFILER_ACTIVE") == "1"
        cuda_range = os.environ.get("KARSI_CUDA_PROFILER_RANGE") == "1"
        if vendor_active:
            with torch.no_grad():
                as_tuple(fn(**inputs_a))
                _SYNC()
                if cuda_range and torch.cuda.is_available():
                    cudart = torch.cuda.cudart()
                    cudart.cudaProfilerStart()
                    try:
                        as_tuple(fn(**inputs_a))
                        _SYNC()
                    finally:
                        cudart.cudaProfilerStop()
                else:
                    as_tuple(fn(**inputs_a))
                    _SYNC()
            meta = extract_triton_compile_metadata(mod)
            parts = [f"case {args.case} (sid={sid}) {prob['shapes'][sid]['input_kwargs']}: vendor_capture=single_clean_call"]
            if meta:
                parts.append(f"compile_meta: n_regs={meta.get('n_regs', '-')} n_spills={meta.get('n_spills', 0)} shared_bytes={meta.get('shared_bytes', 0)}")
            root = os.environ.get("TRITON_CACHE_DIR", "")
            if args.cache_dir:
                export_lowered_ir_artifacts([root], args.cache_dir)
            print("; ".join(parts))
            return
        with torch.no_grad():
            sample_outs = as_tuple(fn(**inputs_a))
            _SYNC()
            full_io_bytes = _estimate_tensor_bytes(inputs_a) + _estimate_tensor_bytes(sample_outs)
            del sample_outs
            event_pairs = [(_EVENT(enable_timing=True), _EVENT(enable_timing=True)) for _ in range(20)]
            for e0, e1 in event_pairs:
                queue_stream_busy_guard(100_000, torch_mod=torch)
                _RECORD(e0)
                fn(**inputs_a)
                _RECORD(e1)
            _SYNC()
            times = [float(_ELAPSED(e0, e1)) * 1000.0 for e0, e1 in event_pairs]
        times.sort()
        med = times[len(times) // 2]
        rinfo = prob["roof"].get("shapes", {}).get(sid, {})
        nbytes = int(rinfo.get("semantic_Q_read_bytes", 0)) + int(rinfo.get("semantic_Q_write_bytes", 0))
        gbps = nbytes / (med * 1e-6) / 1e9 if med > 0 else 0.0
        io_note = f" [{full_io_bytes/1e6:.0f}MB full tensor IO]" if full_io_bytes > max(nbytes * 1.5, 64e6) else ""
        hot = capture_torch_subkernel_hotspots(lambda: fn(**inputs_a))
        meta = extract_triton_compile_metadata(mod)
        parts = [
            f"case {args.case} (sid={sid}) {prob['shapes'][sid]['input_kwargs']}: gpu_event_us={med:.1f}us warm, "
            f"~{nbytes/1e6:.2f}MB min traffic{io_note}, {gbps:.0f} GB/s ({100*gbps/args.peak_gbps:.0f}% of {args.peak_gbps:.0f} GB/s peak)"
        ]
        if hot:
            parts.append(hot)
        if meta:
            parts.append(f"compile_meta: n_regs={meta.get('n_regs', '-')} n_spills={meta.get('n_spills', 0)} shared_bytes={meta.get('shared_bytes', 0)}")
        root = os.environ.get("TRITON_CACHE_DIR", "")
        if args.cache_dir:
            export_lowered_ir_artifacts([root], args.cache_dir)
        seen_kmeta = set()
        for meta_p in sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
            try:
                m = json.load(open(meta_p))
            except Exception:
                continue
            if isinstance(m, dict) and "num_warps" in m:
                kline = (
                    f"kernel {m.get('name', '?')}: warps={m.get('num_warps')} stages={m.get('num_stages')} "
                    f"lds={m.get('shared', 0)}B waves_per_eu={m.get('waves_per_eu', '-')}"
                )
                if kline not in seen_kmeta:
                    seen_kmeta.add(kline)
                    parts.append(kline)
        print("; ".join(parts))

    def cmd_resident(prob):
        import collections
        import contextlib
        import traceback

        real_stdout = sys.stdout
        data_cache = collections.OrderedDict()
        data_bytes = [0]
        ref_cache = {}
        replay_cache = collections.OrderedDict()
        replay_bytes = [0]
        warm_cache = collections.OrderedDict()
        warm_bytes = [0]
        mod_cache = {}
        corner_cache = {}
        res_cache = ResidentCaseCache()
        flush_buf = [None, 0]
        oracle_dir = os.path.join("/tmp", "karsi-off-resident-oracle")
        ref_disk_dir = problem_ref_cache_dir(args.problem_dir)
        prob_oracle_tag = os.path.basename(ref_disk_dir)
        os.makedirs(oracle_dir, exist_ok=True)
        os.makedirs(ref_disk_dir, exist_ok=True)

        try:
            vram_mb = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
        except Exception:
            vram_mb = 8192
        default_data_mb = min(9216, max(4096, int(vram_mb * 0.38)))
        default_replay_mb = 512
        default_warm_mb = 512
        max_data_bytes = int(os.environ.get("KARSI_RESIDENT_DATA_MAX_MB", str(default_data_mb))) * 1024 * 1024
        max_replay_bytes = int(os.environ.get("KARSI_RESIDENT_REPLAY_MAX_MB", str(default_replay_mb))) * 1024 * 1024
        max_warm_bytes = int(os.environ.get("KARSI_RESIDENT_WARM_MAX_MB", str(default_warm_mb))) * 1024 * 1024
        replay_out_cpu_cache = collections.OrderedDict()
        replay_out_cpu_bytes = [0]
        max_replay_out_cpu_bytes = 8192 * 1024 * 1024

        def _tensors_nbytes(obj) -> int:
            if torch.is_tensor(obj):
                return int(obj.numel() * obj.element_size())
            if isinstance(obj, dict):
                return sum(_tensors_nbytes(v) for v in obj.values())
            if isinstance(obj, (list, tuple)):
                return sum(_tensors_nbytes(v) for v in obj)
            return 0

        def _case_cache_key(case, seed_val, prof, alpha):
            return (case, seed_val, prof, float(alpha)) if prof != "standard" else (case, seed_val)

        def get_warm_case(case, seed, workload_profile=None, zipf_alpha=None):
            prof = workload_profile or args.workload_profile
            alpha = float(args.zipf_alpha if zipf_alpha is None else zipf_alpha)
            wup_offset = int(os.environ.get("KARSI_WARMUP_SEED_OFFSET", "31337"))
            w_seed = seed + wup_offset
            key = _case_cache_key(case, w_seed, prof, alpha)
            if key in warm_cache:
                warm_cache.move_to_end(key)
                iw, chk, eb = warm_cache[key]
                return iw, chk, eb, False
            _, _, inputs_warm = build_single_input(prob, case, w_seed, workload_profile=prof, zipf_alpha=alpha)
            entry_bytes = _tensors_nbytes(inputs_warm)
            chk = {k: checksum(v) for k, v in inputs_warm.items() if torch.is_tensor(v)}
            if entry_bytes > max_warm_bytes:
                return inputs_warm, chk, entry_bytes, True
            while len(warm_cache) >= 1 and (warm_bytes[0] + entry_bytes > max_warm_bytes):
                _, (_, _, old_b) = warm_cache.popitem(last=False)
                warm_bytes[0] = max(0, warm_bytes[0] - old_b)
            warm_cache[key] = (inputs_warm, chk, entry_bytes)
            warm_bytes[0] += entry_bytes
            return inputs_warm, chk, entry_bytes, False

        def get_replay_case(case, seed, workload_profile=None, zipf_alpha=None):
            prof = workload_profile or args.workload_profile
            alpha = float(args.zipf_alpha if zipf_alpha is None else zipf_alpha)
            rep_seed = seed + int(os.environ.get("KARSI_REPLAY_SEED_OFFSET", "15485863"))
            key = _case_cache_key(case, rep_seed, prof, alpha)
            if key in replay_cache:
                replay_cache.move_to_end(key)
                rep_in, want_rep, rep_chk, _ = replay_cache[key]
                return rep_in, want_rep, rep_chk, False
            _, rep_init_kw, rep_inputs = build_single_input(prob, case, rep_seed, workload_profile=prof, zipf_alpha=alpha)

            if key in replay_out_cpu_cache:
                replay_out_cpu_cache.move_to_end(key)
                want_rep, _ = replay_out_cpu_cache[key]
            else:
                def _compute_resident_replay():
                    rep_ref = prob["ref_cls"](**rep_init_kw).eval()
                    with torch.no_grad():
                        out = [t.detach().cpu() for t in as_tuple(rep_ref(**rep_inputs))]
                        _SYNC()
                    return out

                want_rep, _ = load_or_cache_replay_outputs(args.problem_dir, case, rep_seed, _compute_resident_replay, profile_suffix=profile_ref_suffix(prof, alpha))
                out_cpu_b = _tensors_nbytes(want_rep)
                while len(replay_out_cpu_cache) >= 1 and (replay_out_cpu_bytes[0] + out_cpu_b > max_replay_out_cpu_bytes):
                    _, (_, old_cb) = replay_out_cpu_cache.popitem(last=False)
                    replay_out_cpu_bytes[0] = max(0, replay_out_cpu_bytes[0] - old_cb)
                replay_out_cpu_cache[key] = (want_rep, out_cpu_b)
                replay_out_cpu_bytes[0] += out_cpu_b
            entry_bytes = _tensors_nbytes(rep_inputs)
            rep_chk = {k: checksum(v) for k, v in rep_inputs.items() if torch.is_tensor(v)}
            if entry_bytes > max_replay_bytes:
                return rep_inputs, want_rep, rep_chk, True
            while len(replay_cache) >= 1 and (replay_bytes[0] + entry_bytes > max_replay_bytes):
                _, (_, _, _, old_b) = replay_cache.popitem(last=False)
                replay_bytes[0] = max(0, replay_bytes[0] - old_b)
            replay_cache[key] = (rep_inputs, want_rep, rep_chk, entry_bytes)
            replay_bytes[0] += entry_bytes
            return rep_inputs, want_rep, rep_chk, False

        def get_case(case, seed, workload_profile=None, zipf_alpha=None):
            prof = workload_profile or args.workload_profile
            alpha = float(args.zipf_alpha if zipf_alpha is None else zipf_alpha)
            psuf = profile_ref_suffix(prof, alpha)
            key = _case_cache_key(case, seed, prof, alpha)
            if key in data_cache:
                data_cache.move_to_end(key)
                case_io, _ = data_cache[key]
            else:
                case_io = build_inputs(prob, case, seed, workload_profile=prof, zipf_alpha=alpha)
                entry_b = _tensors_nbytes(case_io[2]) + _tensors_nbytes(case_io[3])
                evicted = False
                while len(data_cache) >= 1 and (data_bytes[0] + entry_b > max_data_bytes):
                    _, (_, old_b) = data_cache.popitem(last=False)
                    data_bytes[0] = max(0, data_bytes[0] - old_b)
                    evicted = True
                if evicted or entry_b >= (512 << 20):
                    torch.cuda.empty_cache()
                data_cache[key] = (case_io, entry_b)
                data_bytes[0] += entry_b
            if key not in ref_cache:
                ref_path = os.path.join(ref_disk_dir, f"ref_case_{case}_seed_{seed}{psuf}.pt")
                if os.path.exists(ref_path):
                    try:
                        ref_cache[key] = torch.load(ref_path)
                        return case_io, ref_cache[key]
                    except Exception:
                        pass
                _, init_kw, ia, ib = case_io
                if (_tensors_nbytes(ia) + _tensors_nbytes(ib)) >= (512 << 20):
                    warm_cache.clear()
                    warm_bytes[0] = 0
                    replay_cache.clear()
                    replay_bytes[0] = 0
                    torch.cuda.empty_cache()
                ref_m = prob["ref_cls"](**init_kw).eval()
                with torch.no_grad():
                    raw_a = as_tuple(ref_m(**ia))
                    allowed_a = sorted(detect_overlapping_output_indices(raw_a, ia))
                    oa = [t.detach().cpu() for t in raw_a]
                    del raw_a
                    torch.cuda.empty_cache()
                    raw_b = as_tuple(ref_m(**ib))
                    allowed_b = sorted(detect_overlapping_output_indices(raw_b, ib))
                    ob = [t.detach().cpu() for t in raw_b]
                    del raw_b
                    torch.cuda.empty_cache()
                ref_cache[key] = {"A": oa, "B": ob, "allowed_alias_a": allowed_a, "allowed_alias_b": allowed_b}
                try:
                    _fast_torch_save(ref_cache[key], ref_path)
                except Exception:
                    pass
            return case_io, ref_cache[key]

        def profile_cases(req):
            src = req["source_path"]
            cases = req.get("cases") or [int(req.get("case") or 1)]
            seed = int(req.get("seed") or args.seed)
            src_sha = _sha256_file(src)
            req_cache = req.get("cache_dir") or ""
            cache_dir = os.path.join(req_cache, "triton") if req_cache else os.path.join("/tmp", "karsi-off-res-" + src_sha[:16])
            os.environ["TRITON_CACHE_DIR"] = cache_dir
            with contextlib.redirect_stdout(sys.stderr):
                if src_sha not in mod_cache:
                    mod_cache[src_sha] = load_candidate_mod(src)
                mod = mod_cache[src_sha]
                lines = []
                for c in cases:
                    c = int(c)
                    c_seed = seed + c if req.get("cases") else seed
                    (sid, init_kw, ia, _), _ = get_case(c, c_seed)
                    fn = make_runner(mod, init_kw)
                    with torch.no_grad():
                        sample_outs = as_tuple(fn(**ia))
                        _SYNC()
                        full_io_bytes = _tensors_nbytes(ia) + _tensors_nbytes(sample_outs)
                        del sample_outs
                        event_pairs = [(_EVENT(enable_timing=True), _EVENT(enable_timing=True)) for _ in range(15)]
                        for e0, e1 in event_pairs:
                            queue_stream_busy_guard(100_000, torch_mod=torch)
                            _RECORD(e0)
                            fn(**ia)
                            _RECORD(e1)
                        _SYNC()
                        times = [float(_ELAPSED(e0, e1)) * 1000.0 for e0, e1 in event_pairs]
                    times.sort()
                    med = times[len(times) // 2]
                    rinfo = prob["roof"].get("shapes", {}).get(sid, {})
                    nbytes = int(rinfo.get("semantic_Q_read_bytes", 0)) + int(rinfo.get("semantic_Q_write_bytes", 0))
                    gbps = nbytes / (med * 1e-6) / 1e9 if med > 0 else 0.0
                    io_note = f" [{full_io_bytes/1e6:.0f}MB full tensor IO]" if full_io_bytes > max(nbytes * 1.5, 64e6) else ""
                    hot = capture_torch_subkernel_hotspots(lambda: fn(**ia))
                    line = (
                        f"case {c} (sid={sid}) {prob['shapes'][sid]['input_kwargs']}: gpu_event_us={med:.1f}us warm, "
                        f"~{nbytes/1e6:.2f}MB min traffic{io_note}, {gbps:.0f} GB/s ({100*gbps/args.peak_gbps:.0f}% of {args.peak_gbps:.0f} GB/s peak)"
                    )
                    if hot:
                        line += "; " + hot
                    lines.append(line)
                if req_cache:
                    export_lowered_ir_artifacts([cache_dir], req_cache)
                meta = extract_triton_compile_metadata(mod, cache_dir)
                if meta:
                    lines.append(
                        f"compile_meta: n_regs={meta.get('n_regs', '-')} n_spills={meta.get('n_spills', 0)} shared_bytes={meta.get('shared_bytes', 0)}"
                    )
                seen_kmeta = set()
                for meta_p in sorted(glob.glob(os.path.join(cache_dir, "**", "*.json"), recursive=True)):
                    try:
                        m = json.load(open(meta_p))
                    except Exception:
                        continue
                    if isinstance(m, dict) and "num_warps" in m:
                        kline = (
                            f"kernel {m.get('name', '?')}: warps={m.get('num_warps')} stages={m.get('num_stages')} "
                            f"lds={m.get('shared', 0)}B waves_per_eu={m.get('waves_per_eu', '-')}"
                        )
                        if kline not in seen_kmeta:
                            seen_kmeta.add(kline)
                            lines.append(kline)
                return "\n".join(lines)

        def handle_case(req, case, seed):
            src = req["source_path"]
            samples = max(2, int(req.get("samples") or 4))
            flush_bytes = int(req.get("flush_bytes") or args.flush_bytes)
            timing_mode = req.get("timing_mode") or "cold"
            monitor = req.get("monitor", "noop")
            src_sha = _sha256_file(src)
            req_cache = req.get("cache_dir") or ""
            cache_dir = os.path.join(req_cache, "triton") if req_cache else os.path.join("/tmp", "karsi-off-res-" + src_sha[:16])
            os.environ["TRITON_CACHE_DIR"] = cache_dir

            with contextlib.redirect_stdout(sys.stderr):
                try:
                    if src_sha not in mod_cache:
                        mod_cache[src_sha] = load_candidate_mod(src)
                    mod = mod_cache[src_sha]
                except Exception:
                    return {
                        "source_sha256": src_sha,
                        "correct": False,
                        "compile_ok": False,
                        "compile_stderr": traceback.format_exc()[-4000:],
                        "error_stage": "compile",
                        "cache_dir": cache_dir,
                    }

                if src_sha not in corner_cache:
                    corner_cache[src_sha] = run_corner_checks(prob, mod, DEVICE)
                c_ok, c_err = corner_cache[src_sha]

                prof = req.get("workload_profile") or args.workload_profile
                alpha = float(req.get("zipf_alpha") or args.zipf_alpha)
                psuf = profile_ref_suffix(prof, alpha)
                case_key = _case_cache_key(case, seed, prof, alpha)
                rep_off = int(os.environ.get("KARSI_REPLAY_SEED_OFFSET", "15485863"))
                wup_off = int(os.environ.get("KARSI_WARMUP_SEED_OFFSET", "31337"))
                want_gc = bool(req.get("check_graph_capture") or args.check_graph_capture)
                case_io, ref = get_case(case, seed, workload_profile=prof, zipf_alpha=alpha)
                (_, init_kw, ia, ib) = case_io
                cached_ver = res_cache.get_verified(src_sha, case, seed) if (prof == "standard" and not want_gc) else None
                if cached_ver is not None:
                    # Fast timing path for already-preflighted (src_sha, case, seed): skips redundant A/B check
                    # and 16K-float JSON disk rewrite while preserving live stat-checked native_signature,
                    # per-(src_sha, case) compile metadata, input-mutation checksum guards, and post_bench_replay!
                    oracle_path, saved_sa, saved_sb = cached_ver
                    meta = res_cache.get_meta(src_sha, case)
                else:
                    sa = {k: checksum(v) for k, v in ia.items() if torch.is_tensor(v)}
                    sb = {k: checksum(v) for k, v in ib.items() if torch.is_tensor(v)}
                    out_layouts = prob.get("meta", {}).get("output_layouts") or ()
                    allowed_a = ref.get("allowed_alias_a")
                    if allowed_a is None:
                        allowed_a = get_ref_allowed_aliases(prob, case, init_kw, ia)
                    allowed_b = ref.get("allowed_alias_b")
                    if allowed_b is None:
                        allowed_b = get_ref_allowed_aliases(prob, case, init_kw, ib)
                    errors = []
                    n_out = len(ref["A"])
                    e_s, g_s, inf_bad_a = [], [], 0
                    eb_s, gb_s, inf_bad_b = [], [], 0
                    try:
                        fn = make_runner(mod, init_kw)
                        with torch.no_grad():
                            raw_a = as_tuple(fn(**ia))
                            _SYNC()
                            integ_a = check_raw_outputs_integrity(raw_a, ia, out_layouts, allowed_a)
                            if integ_a:
                                errors.append(f"case{case}[A]: {integ_a}")
                            oa = list(raw_a)
                            del raw_a
                            if len(oa) != n_out:
                                errors.append(f"returned {len(oa)} outputs on A, expected {n_out}")
                            else:
                                errors.extend(compare_output_list(f"case{case}[A]", oa, ref["A"], prob["atol"], prob["rtol"]))
                                e_s, g_s, inf_bad_a = sample_oracle_outputs(ref["A"], oa)
                            del oa

                            raw_b = as_tuple(fn(**ib))
                            _SYNC()
                            integ_b = check_raw_outputs_integrity(raw_b, ib, out_layouts, allowed_b)
                            if integ_b:
                                errors.append(f"case{case}[B]: {integ_b}")
                            ob = list(raw_b)
                            del raw_b
                            if len(ob) != n_out:
                                errors.append(f"returned {len(ob)} outputs on B, expected {n_out}")
                            else:
                                errors.extend(compare_output_list(f"case{case}[B]", ob, ref["B"], prob["atol"], prob["rtol"]))
                                eb_s, gb_s, inf_bad_b = sample_oracle_outputs(ref["B"], ob)
                            del ob
                            if (_tensors_nbytes(ia) + _tensors_nbytes(ib)) >= (256 << 20):
                                torch.cuda.empty_cache()
                    except Exception as exc:
                        res_cache.evict_on_mutation(
                            src_sha, case, seed, data_cache, replay_cache, rep_off,
                            data_key=case_key, data_bytes=data_bytes,
                        )
                        torch.cuda.empty_cache()
                        is_oom, _, oom_msg = classify_oom_exc(exc, "candidate")
                        if is_oom:
                            return {
                                "source_sha256": src_sha,
                                "correct": False,
                                "compile_ok": True,
                                "check_stderr": oom_msg[:4000],
                                "oom_kind": "candidate_oom",
                                "error_stage": "candidate_oom",
                                "cache_dir": cache_dir,
                            }
                        return {
                            "source_sha256": src_sha,
                            "correct": False,
                            "compile_ok": False,
                            "compile_stderr": traceback.format_exc()[-4000:],
                            "error_stage": "compile",
                            "cache_dir": cache_dir,
                        }

                    meta = extract_triton_compile_metadata(mod, cache_dir)
                    mut = [k for k in sa if checksum(ia[k]) != sa[k]] + [k for k in sb if checksum(ib[k]) != sb[k]]
                    if mut:
                        errors.append(f"mutated read-only input(s): {sorted(set(mut))}")
                        res_cache.evict_on_mutation(
                            src_sha, case, seed, data_cache, replay_cache, rep_off,
                            data_key=case_key, data_bytes=data_bytes,
                        )
                    oracle_path = ""
                    if e_s:
                        oracle_path = os.path.join(oracle_dir, f"{prob_oracle_tag}_{src_sha[:16]}_c{case}_s{seed}{psuf}.json")
                        with open(oracle_path, "w") as f:
                            json.dump(
                                {
                                    "expected": e_s,
                                    "output": g_s,
                                    "expected_b": eb_s,
                                    "output_b": gb_s,
                                    "mutated_input": bool(mut),
                                    "inf_mismatch_count": int(inf_bad_a + inf_bad_b),
                                    "config": oracle_config_for_outputs(ref["A"]),
                                },
                                f,
                                allow_nan=False,
                            )
                    if errors:
                        return {
                            "source_sha256": src_sha,
                            "correct": False,
                            "compile_ok": True,
                            "corner_checks_passed": c_ok,
                            "corner_error": c_err,
                            "check_stderr": " | ".join(errors)[:4000],
                            "error_stage": "check",
                            "cache_dir": cache_dir,
                            "oracle_out_path": oracle_path,
                            **meta,
                        }
                    if not c_ok:
                        return {
                            "source_sha256": src_sha,
                            "correct": False,
                            "compile_ok": True,
                            "corner_checks_passed": False,
                            "corner_error": c_err,
                            "error_stage": "corner_check",
                            "cache_dir": cache_dir,
                            "oracle_out_path": oracle_path,
                            **meta,
                        }
                    if bool(req.get("check_graph_capture") or args.check_graph_capture):
                        gc_ok, gc_err, gc_meta = _run_official_graph_capture_gate(
                            prob, mod, case, init_kw, ia, ib, allowed_alias=allowed_a
                        )
                        if not gc_ok:
                            return {
                                "source_sha256": src_sha,
                                "correct": False,
                                "compile_ok": True,
                                "corner_checks_passed": True,
                                "graph_capture_passed": False,
                                "graph_capture": gc_meta,
                                "check_stderr": str(gc_err)[:4000],
                                "error_stage": "graph_capture",
                                "cache_dir": cache_dir,
                                "oracle_out_path": oracle_path,
                                **meta,
                            }
                    saved_sa, saved_sb = sa, sb
                    if prof == "standard" and not want_gc:
                        res_cache.put_verified(src_sha, case, seed, oracle_path, saved_sa, saved_sb, meta)

                need = max(flush_bytes // 4, 1)
                if flush_buf[0] is None or flush_buf[1] != need:
                    flush_buf[0] = alloc_clean_l2_flush(max(flush_bytes, 4096), device=DEVICE, torch_mod=torch)
                    flush_buf[1] = need
                heavy_case = (_tensors_nbytes(ia) + _tensors_nbytes(ib)) >= (256 << 20)
                if heavy_case:
                    torch.cuda.empty_cache()
                times, rep_errs, wall_med = _bench_one(
                    prob, mod, case, seed, samples, flush_buf[0], timing_mode,
                    cached_io=case_io,
                    lazy_warm_fn=lambda: get_warm_case(case, seed, workload_profile=prof, zipf_alpha=alpha),
                    lazy_replay_fn=lambda: get_replay_case(case, seed, workload_profile=prof, zipf_alpha=alpha),
                )
                if heavy_case:
                    torch.cuda.empty_cache()
                mut_after = (
                    [k for k in saved_sa if checksum(ia[k]) != saved_sa[k]]
                    + [k for k in saved_sb if checksum(ib[k]) != saved_sb[k]]
                )
                if mut_after or any("mutated read-only input" in e for e in rep_errs):
                    # Evict poisoned cached inputs immediately so subsequent slots rebuild clean tensors.
                    rep_key = _case_cache_key(case, seed + rep_off, prof, alpha)
                    warm_key = _case_cache_key(case, seed + wup_off, prof, alpha)
                    old_rep = replay_cache.pop(rep_key, None)
                    if old_rep is not None:
                        replay_bytes[0] = max(0, replay_bytes[0] - old_rep[3])
                    old_warm = warm_cache.pop(warm_key, None)
                    if old_warm is not None:
                        warm_bytes[0] = max(0, warm_bytes[0] - old_warm[2])
                    res_cache.evict_on_mutation(
                        src_sha, case, seed, data_cache, replay_cache, rep_off,
                        data_key=case_key, data_bytes=data_bytes,
                    )
                    if mut_after:
                        rep_errs.append(f"mutated read-only input(s) during benchmark: {sorted(set(mut_after))}")
                sig = fast_native_signature(cache_dir, src_sha, res_cache.file_hashes)
                med = float(statistics.median(times))
                res = {
                    "source_sha256": src_sha,
                    "native_signature": sig,
                    "correct": len(rep_errs) == 0,
                    "compile_ok": True,
                    "samples_us": times,
                    "median_us": med,
                    "gpu_event_us": med,
                    "wall_us": wall_med,
                    "corner_checks_passed": True,
                    "cache_dir": cache_dir,
                    "oracle_out_path": oracle_path,
                    **meta,
                    "cold_protocol": {
                        "schema": "kernel-agent-rsi-cold/v1",
                        "timing_mode": timing_mode,
                        "samples": len(times),
                        "flush_bytes": flush_bytes,
                        "pre_call_flushes": len(times) if timing_mode == "cold" else 0,
                        "aggregation": "median",
                    },
                    "environment_protocol": {
                        "schema": "kernel-agent-rsi-env/v1",
                        "backend": monitor,
                        "before_percent": 0,
                        "after_percent": 0,
                    },
                }
                if rep_errs:
                    res["error_stage"] = "post_bench_replay"
                    res["check_stderr"] = ("post_bench_replay: " + " | ".join(rep_errs))[:4000]
                return res

        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req_id = 0
            try:
                req = json.loads(line)
                req_id = req.get("id", 0)
                action = req.get("action") or "measure"
                if action == "profile":
                    resp = {"id": req_id, "ok": True, "profile_text": profile_cases(req)}
                elif req.get("cases"):
                    base_seed = int(req.get("seed") or args.seed)
                    results = {}
                    check_fails = 0
                    abort_template = None
                    for c in req["cases"]:
                        cid = int(c)
                        if abort_template is not None:
                            results[str(cid)] = dict(abort_template)
                            continue
                        r_one = handle_case(req, cid, base_seed + cid)
                        results[str(cid)] = r_one
                        if not r_one.get("correct", False):
                            try:
                                _SYNC()
                            except Exception:
                                pass
                            st = str(r_one.get("error_stage") or "")
                            check_fails += 1
                            if st in ("compile", "corner_check", "candidate_oom") or check_fails >= 2:
                                abort_template = {
                                    "source_sha256": r_one.get("source_sha256", ""),
                                    "correct": False,
                                    "compile_ok": r_one.get("compile_ok", False),
                                    "error_stage": st or "check",
                                    "cache_dir": r_one.get("cache_dir", ""),
                                }
                                if "corner_checks_passed" in r_one:
                                    abort_template["corner_checks_passed"] = r_one["corner_checks_passed"]
                                if r_one.get("corner_error"):
                                    abort_template["corner_error"] = r_one["corner_error"]
                                if r_one.get("compile_stderr"):
                                    abort_template["compile_stderr"] = f"skipped after case {cid} {st} failure: " + str(r_one["compile_stderr"])[:1200]
                                if r_one.get("check_stderr"):
                                    abort_template["check_stderr"] = f"skipped after case {cid} {st} failure: " + str(r_one["check_stderr"])[:1200]
                    resp = {"id": req_id, "ok": True, "results": results}
                else:
                    cid = int(req.get("case") or 1)
                    seed = int(req.get("seed") or args.seed)
                    resp = {"id": req_id, "ok": True, "result": handle_case(req, cid, seed)}
            except Exception:
                torch.cuda.empty_cache()
                resp = {"id": req_id, "ok": False, "error": traceback.format_exc()[-2000:]}
            real_stdout.write(json.dumps(resp) + "\n")
            real_stdout.flush()

    def cmd_inspect(prob):
        cases = case_list()
        out_cases = []
        all_tags = set()
        out_dtypes = prob.get("meta", {}).get("output_dtypes") or {}
        if isinstance(out_dtypes, dict) and len(out_dtypes) > 1:
            all_tags.add("multi_output")
        for v in (out_dtypes.values() if isinstance(out_dtypes, dict) else ()):
            if any(k in str(v).lower() for k in ("int", "bool")):
                all_tags.add("int_output")
        for case in cases:
            sid, _, inputs_a = build_single_input(prob, case, args.seed + case)
            inp_kw = dict(prob["shapes"][sid].get("input_kwargs") or {})
            tensors = []
            case_tags = set()
            for name, val in inputs_a.items():
                if torch.is_tensor(val):
                    tensors.append({
                        "name": name,
                        "dtype": str(val.dtype).replace("torch.", ""),
                        "shape": list(val.shape),
                        "stride": list(val.stride()),
                        "numel": int(val.numel()),
                    })
                    if not val.is_contiguous():
                        case_tags.add("non_unit_stride")
                    if "state" in name.lower():
                        case_tags.add("recurrent_state")
                    if val.shape and val.shape[-1] >= 65536:
                        case_tags.add("large_vocab")
                    if val.shape and (val.shape[-1] % 16 != 0):
                        case_tags.add("unaligned_tail")
            if inp_kw.get("num_q_heads") and inp_kw.get("num_v_heads") and inp_kw["num_q_heads"] != inp_kw["num_v_heads"]:
                case_tags.add("gqa_broadcast")
            if inp_kw.get("num_query_heads") and inp_kw.get("num_kv_heads") and inp_kw["num_query_heads"] != inp_kw["num_kv_heads"]:
                case_tags.add("gqa_broadcast")
            all_tags.update(case_tags)
            out_cases.append({
                "case": case,
                "axes": inp_kw,
                "tensors": tensors,
                "tags": sorted(case_tags),
            })
            del inputs_a
        print(json.dumps({"available": True, "cases": out_cases, "tags": sorted(all_tags)}))

    prob = load_problem()
    {
        "compile": cmd_compile,
        "reference": cmd_reference,
        "reference-multi": cmd_reference_multi,
        "check": cmd_check,
        "check-multi": cmd_check_multi,
        "bench": cmd_bench,
        "bench-multi": cmd_bench_multi,
        "profile": cmd_profile,
        "inspect": cmd_inspect,
        "resident": cmd_resident,
    }[args.action](prob)


if __name__ == "__main__":
    main()
