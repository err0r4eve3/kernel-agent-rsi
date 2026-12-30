"""Shared tensor mismatch coordinate, ratio, and outer-slice localization helpers.

Pure Python stdlib at import time (`torch` is passed by caller or imported lazily) so unit tests
with lightweight mock tensors or without PyTorch run anywhere.
"""

from __future__ import annotations

import math
from typing import Any


def unravel_flat_index(flat_idx: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    """Convert a row-major flat element index into multi-dimensional coordinates."""
    if not shape:
        return ()
    coords: list[int] = []
    rem = int(flat_idx)
    for dim in reversed(shape):
        d = max(1, int(dim))
        coords.append(rem % d)
        rem //= d
    coords.reverse()
    return tuple(coords)


def format_outer_slice_counts(bad_mask: Any, shape: tuple[int, ...]) -> str:
    """Summarize bad-element counts along axis 0 when `1 < shape[0] <= 16`."""
    if len(shape) < 2 or shape[0] <= 1 or shape[0] > 16 or not hasattr(bad_mask, "reshape"):
        return ""
    per0 = bad_mask.reshape(shape[0], -1)
    slice_n = int(per0.shape[1])
    items = [f"{b}:{int(per0[b].sum())}/{slice_n}" for b in range(shape[0])]
    return f"[{', '.join(items)}]"


def localize_bad_mask(got_f: Any, ref_f: Any, bad_mask: Any, diff: Any, torch_mod: Any = None) -> dict[str, Any]:
    """Extract shape, first/worst coordinates, values, got/ref scale ratio, and axis-0 distribution."""
    shp = tuple(int(d) for d in getattr(ref_f, "shape", ()))
    gf_flat = got_f.flatten()
    rf_flat = ref_f.flatten()
    bad_flat = bad_mask.flatten()
    if torch_mod is not None:
        first_i = int(torch_mod.nonzero(bad_flat)[0])
    else:
        first_i = int(bad_flat.nonzero(as_tuple=False)[0])
    worst_i = _find_worst_flat_index(diff, bad_flat, first_i)
    wg = float(gf_flat[worst_i])
    wr = float(rf_flat[worst_i])
    fg = float(gf_flat[first_i])
    fr = float(rf_flat[first_i])
    info: dict[str, Any] = {
        "shape": shp,
        "first_idx": first_i,
        "first_at": unravel_flat_index(first_i, shp),
        "first_got": fg,
        "first_ref": fr,
        "worst_idx": worst_i,
        "worst_at": unravel_flat_index(worst_i, shp),
        "worst_got": wg,
        "worst_ref": wr,
    }
    if math.isfinite(wg) and math.isfinite(wr) and abs(wr) >= 1e-6:
        info["worst_ratio"] = wg / wr
    by0 = format_outer_slice_counts(bad_mask, shp)
    if by0:
        info["by_dim0"] = by0
    return info


def _find_worst_flat_index(diff: Any, bad_flat: Any, fallback_idx: int) -> int:
    diff_flat = diff.flatten()
    if not hasattr(diff_flat, "clone") or not hasattr(diff_flat, "argmax"):
        return fallback_idx
    masked_diff = diff_flat.clone()
    masked_diff[~bad_flat] = -1.0
    if bool(masked_diff.isnan().any()) or bool(masked_diff.isinf().any()):
        return fallback_idx
    return int(masked_diff.argmax())


def format_float_mismatch_line(
    name: str,
    g: Any,
    w: Any,
    diff: Any,
    bad: Any,
    inf_bad: Any,
    eff_atol: float,
    eff_rtol: float,
    torch_mod: Any,
) -> str:
    """Format a localized single-line tolerance mismatch diagnostic for FlashInfer harness checks."""
    finite = diff[torch_mod.isfinite(diff)]
    if finite.numel():
        mx = float(finite.max())
    elif bool(inf_bad[bad].any()):
        mx = float("inf")
    else:
        mx = float("nan")
    extra = ""
    if bool(torch_mod.isfinite(g).all()) and bool(torch_mod.isfinite(w).all()) and g.numel() >= 4:
        gn = float(torch_mod.linalg.vector_norm(g))
        wn = float(torch_mod.linalg.vector_norm(w))
        cos = float(torch_mod.dot(g.flatten(), w.flatten()) / max(gn * wn, 1e-12)) if (gn > 0 and wn > 0) else 0.0
        nratio = (gn / wn) if wn > 1e-12 else float("nan")
        extra = f"; cos_sim={cos:.5f} norm_ratio={nratio:.4f}"
    loc = localize_bad_mask(g, w, bad, diff, torch_mod)
    ratio_s = f" ratio={loc['worst_ratio']:.4g}" if "worst_ratio" in loc else ""
    worst_s = ""
    if loc["worst_idx"] != loc["first_idx"]:
        worst_s = f"; worst_at={loc['worst_at']} got={loc['worst_got']:.5g} want={loc['worst_ref']:.5g}{ratio_s}"
    elif ratio_s:
        worst_s = f";{ratio_s}"
    dim0_s = f"; by_dim0={loc['by_dim0']}" if "by_dim0" in loc else ""
    shp_s = f" shape={loc['shape']};" if loc["shape"] else ""
    at_s = f" {loc['first_at']}" if loc["first_at"] else ""
    return (
        f"{name}: {int(bad.sum())}/{bad.numel()} elements outside atol={eff_atol} rtol={eff_rtol};{shp_s} "
        f"max_abs_err={mx:.4g}{extra}; "
        f"first bad flat idx {loc['first_idx']}{at_s}: "
        f"got {loc['first_got']:.5g} want {loc['first_ref']:.5g}{worst_s}{dim0_s}"
    )


def build_interval_violation_summary(
    idx: int,
    shp: tuple[int, ...],
    dt: Any,
    c: Any,
    it: Any,
    joint_z2: bool,
    passes_joint_fn: Any,
    is_fp8_fn: Any,
    torch_mod: Any,
) -> dict[str, Any] | None:
    """Inspect one output tensor against its certified interval and return localized violation details."""
    if tuple(int(d) for d in c.shape) != shp:
        return {"output_index": idx, "reason": "shape_mismatch", "got": tuple(c.shape), "want": shp}
    if c.dtype != dt:
        return {"output_index": idx, "reason": "dtype_mismatch", "got": str(c.dtype), "want": str(dt)}
    if it is None:
        return None
    lo, hi, fin, ref_t = it
    if lo is None:
        bad = fin & (c != ref_t)
        cnt = int(bad.sum())
        if cnt <= 0:
            return None
        first_i = int(torch_mod.nonzero(bad.flatten())[0])
        return {
            "output_index": idx,
            "reason": "integer_mismatch",
            "shape": shp,
            "bad_elements": cnt,
            "total": int(c.numel()),
            "first_at": unravel_flat_index(first_i, shp),
        }
    cf, lof, hif, rf = c.float(), lo.float(), hi.float(), ref_t.float()
    below = torch_mod.where(fin & (cf < lof), lof - cf, torch_mod.zeros_like(cf))
    above = torch_mod.where(fin & (cf > hif), cf - hif, torch_mod.zeros_like(cf))
    excess = torch_mod.maximum(below, above)
    nan_bad = (~fin) & ~((cf == rf) | (torch_mod.isnan(cf) & torch_mod.isnan(rf)))
    bad_mask = (excess > 0) | nan_bad | (fin & torch_mod.isnan(cf))
    bad_cnt = int(bad_mask.sum())
    if bad_cnt > 0:
        mx = float(torch_mod.nan_to_num(excess, nan=float("inf")).max())
        loc = localize_bad_mask(cf, rf, bad_mask, excess, torch_mod)
        out: dict[str, Any] = {
            "output_index": idx,
            "reason": "outside_certified_interval",
            "shape": shp,
            "bad_elements": bad_cnt,
            "total": int(c.numel()),
            "bad_fraction": round(bad_cnt / max(1, int(c.numel())), 6),
            "max_interval_excess": mx,
            "worst_at": loc["worst_at"],
            "got": round(loc["worst_got"], 6) if math.isfinite(loc["worst_got"]) else loc["worst_got"],
            "ref": round(loc["worst_ref"], 6) if math.isfinite(loc["worst_ref"]) else loc["worst_ref"],
        }
        if loc["first_at"] != loc["worst_at"]:
            out["first_at"] = loc["first_at"]
        if "by_dim0" in loc:
            out["by_dim0"] = loc["by_dim0"]
        return out
    if joint_z2 and not is_fp8_fn(c.dtype) and int(c.numel()) >= 256 and not passes_joint_fn(c, lo, hi, fin, ref_t, torch_mod):
        return {
            "output_index": idx,
            "reason": "systematic_z2_or_truncation_bias",
            "shape": shp,
            "bad_elements": int(((c != ref_t) & fin).sum()),
            "total": int(c.numel()),
        }
    return None


def scan_chunked_float_mismatch(
    name: str,
    want_shape: tuple[int, ...],
    want_dtype: Any,
    g_flat: Any,
    w_flat: Any,
    n_elem: int,
    chunk_elems: int,
    dev: Any,
    is_want_fp8: bool,
    fp8_specs: dict[Any, Any],
    eff_atol: float,
    eff_rtol: float,
) -> str | None:
    """Chunked floating-point tolerance check with multi-dimensional coordinate and outer-axis localization."""
    import torch

    bad_cnt = 0
    first_bad_idx = -1
    first_bad_gv = 0.0
    first_bad_wv = 0.0
    worst_bad_idx = -1
    worst_bad_gv = 0.0
    worst_bad_wv = 0.0
    max_abs_err = -1.0
    track_dim0 = len(want_shape) >= 2 and 1 < int(want_shape[0]) <= 16
    slice_n = max(1, n_elem // int(want_shape[0])) if track_dim0 else 1
    dim0_bad = [0] * int(want_shape[0]) if track_dim0 else []

    for start in range(0, n_elem, chunk_elems):
        end = min(start + chunk_elems, n_elem)
        gc = g_flat[start:end].to(device=dev, dtype=torch.float32)
        wc = w_flat[start:end].to(device=dev, dtype=torch.float32)
        finite_mask = torch.isfinite(wc) & torch.isfinite(gc)
        if not bool(finite_mask.any()):
            continue
        wv_abs = torch.where(finite_mask, wc.abs(), torch.zeros_like(wc))
        diff = torch.where(finite_mask, (gc - wc).abs(), torch.zeros_like(wc))
        tol = _chunk_tolerance(wv_abs, want_dtype, is_want_fp8, fp8_specs, eff_atol, eff_rtol, torch)
        bad = finite_mask & (diff > tol)
        cnt = int(bad.sum())
        if cnt <= 0:
            continue
        bad_cnt += cnt
        if first_bad_idx < 0:
            rel_idx = int(torch.nonzero(bad)[0])
            first_bad_idx = start + rel_idx
            first_bad_gv = float(gc[rel_idx])
            first_bad_wv = float(wc[rel_idx])
        masked_diff = torch.where(bad, diff, torch.full_like(diff, -1.0))
        chunk_mx = float(masked_diff.max())
        if chunk_mx > max_abs_err:
            max_abs_err = chunk_mx
            w_rel = int(masked_diff.argmax())
            worst_bad_idx = start + w_rel
            worst_bad_gv = float(gc[w_rel])
            worst_bad_wv = float(wc[w_rel])
        if track_dim0:
            _accumulate_dim0_counts(bad, start, slice_n, dim0_bad, torch)

    if bad_cnt <= 0:
        return None
    shp = tuple(int(d) for d in want_shape)
    first_at = unravel_flat_index(first_bad_idx, shp)
    worst_at = unravel_flat_index(worst_bad_idx, shp)
    extra = f"; first_at={first_at}"
    if worst_bad_idx >= 0 and worst_bad_idx != first_bad_idx:
        extra += f"; worst_at={worst_at} got={worst_bad_gv:.5g} want={worst_bad_wv:.5g}"
    if track_dim0:
        items = ", ".join(f"{b}:{dim0_bad[b]}/{slice_n}" for b in range(len(dim0_bad)))
        extra += f"; by_dim0=[{items}]"
    return (
        f"{name}: {bad_cnt}/{n_elem} elements outside atol={eff_atol} rtol={eff_rtol}; "
        f"shape={shp}; max_abs_err={max_abs_err:.4g}; "
        f"first bad flat idx {first_bad_idx}: got {first_bad_gv:.5g} want {first_bad_wv:.5g}{extra}"
    )


def _chunk_tolerance(wv_abs: Any, want_dtype: Any, is_want_fp8: bool, fp8_specs: dict[Any, Any], eff_atol: float, eff_rtol: float, torch: Any) -> Any:
    if not is_want_fp8:
        return eff_atol + eff_rtol * wv_abs
    _, mant_bits, min_exp = fp8_specs[want_dtype]
    exp_w = torch.where(
        wv_abs > 0.0,
        torch.floor(torch.log2(torch.clamp(wv_abs, min=2.0 ** -30))),
        torch.full_like(wv_abs, float(min_exp)),
    )
    ulp_w = torch.ldexp(
        torch.ones_like(wv_abs),
        (torch.clamp(exp_w, min=float(min_exp)) - float(mant_bits)).to(torch.int32),
    )
    return ulp_w + eff_atol + eff_rtol * wv_abs


def _accumulate_dim0_counts(bad: Any, start: int, slice_n: int, dim0_bad: list[int], torch: Any) -> None:
    bad_offsets = torch.nonzero(bad).reshape(-1) + start
    buckets = torch.clamp(bad_offsets // slice_n, min=0, max=len(dim0_bad) - 1)
    for b in range(len(dim0_bad)):
        dim0_bad[b] += int((buckets == b).sum())
