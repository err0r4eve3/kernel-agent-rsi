"""Adapter-level T1 dynamic certified interval & NaN-gap strided probe gates.

Bridges `karsi_certified_check` (`CertifiedIntervalCache` + `build_adversarial_micro_views`)
into FlashInfer-Trace, Atrex/KernelBench, and Polymorphic MACA/CUDA/Triton adapters
with process-local + disk caching, graceful non-PyTorch fallback, and `KARSI_CERTIFIED_CHECK=0` opt-out.
"""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from typing import Any, Callable

from karsi_certified_check import (
    CertifiedIntervalCache,
    _try_import_torch,
    build_adversarial_micro_views,
    build_inner_strided_micro_views,
    build_input_signature,
    build_prime_tail_micro_views,
    estimate_shadow_bytes,
    promote_reference_source_to_fp64,
)

_GLOBAL_CERT_CACHE = CertifiedIntervalCache(max_entries=64)
_SHADOW_FN_CACHE: OrderedDict[str, Any] = OrderedDict()


def _is_real_torch(torch_mod: Any) -> bool:
    return (
        torch_mod is not None
        and not hasattr(torch_mod, "_mock_name")
        and callable(getattr(torch_mod, "is_tensor", None))
    )


def _certified_enabled() -> bool:
    return os.environ.get("KARSI_CERTIFIED_CHECK", "1").strip() not in ("0", "false", "False", "off")


def _compile_promoted_shadow_fn(ref_source: str, entry_symbol: str) -> Any | None:
    key = hashlib.sha256(f"{entry_symbol}:{ref_source}".encode("utf-8")).hexdigest()
    if key in _SHADOW_FN_CACHE:
        _SHADOW_FN_CACHE.move_to_end(key)
        return _SHADOW_FN_CACHE[key]
    try:
        fp64_src = promote_reference_source_to_fp64(ref_source)
        ns: dict[str, Any] = {}
        exec(compile(fp64_src, "<karsi-fp64-shadow>", "exec"), ns)
        sym = ns.get(entry_symbol)
    except Exception:
        sym = None
    _SHADOW_FN_CACHE[key] = sym
    while len(_SHADOW_FN_CACHE) > 64:
        _SHADOW_FN_CACHE.popitem(last=False)
    return sym


def _cache_for_dir(cache_dir: str) -> CertifiedIntervalCache:
    if not cache_dir:
        return _GLOBAL_CERT_CACHE
    return CertifiedIntervalCache(max_entries=32, cache_dir=cache_dir)


def verify_flashinfer_certified_gate(
    defn: dict[str, Any],
    inputs: dict[str, Any],
    set_a: dict[str, Any],
    outs_a: list[Any],
    cand_fn: Callable[..., Any],
    as_tuple_fn: Callable[[Any, dict[str, Any]], Any],
    *,
    seed: int = 0,
    cache_dir: str = "",
    allow_atomic: bool = False,
    probes_enabled: bool = True,
    prefix: str = "",
) -> list[str]:
    """Run cached float64-shadow certified output interval check + NaN-gap strided micro-view probe
    for FlashInfer-Trace workloads. Returns a list of error strings (empty when clean).
    """
    torch_mod = _try_import_torch()
    if not _certified_enabled() or allow_atomic or not _is_real_torch(torch_mod):
        return []
    if not isinstance(defn, dict) or not defn.get("reference") or not outs_a:
        return []
    if not any(torch_mod.is_tensor(t) and t.is_floating_point() for t in outs_a):
        return []

    in_keys = list((defn.get("inputs") or {}).keys()) or list(inputs.keys())
    base_map: dict[str, Any] = {}
    for k in in_keys:
        if k in set_a:
            base_map[k] = set_a[k]
        elif k in inputs:
            base_map[k] = inputs[k]
    ordered_args = [base_map[k] for k in in_keys if k in base_map]
    ordered_keys = [k for k in in_keys if k in base_map]
    if len(ordered_args) != len(in_keys):
        return []

    shadow_run = _compile_promoted_shadow_fn(str(defn["reference"]), "run")
    ref_run = None
    try:
        ns_ref: dict[str, Any] = {}
        exec(compile(str(defn["reference"]), "<karsi-fi-ref>", "exec"), ns_ref)
        ref_run = ns_ref.get("run")
    except Exception:
        ref_run = None
    if not callable(shadow_run) or not callable(ref_run):
        return []

    errs: list[str] = []
    try:
        with torch_mod.no_grad():
            ref_kw0 = {
                k: (v.clone() if torch_mod.is_tensor(v) else v)
                for k, v in zip(ordered_keys, ordered_args)
            }
            ref_outs = list(as_tuple_fn(ref_run(**ref_kw0), defn))

        def _shadow_eval(arg_list: list[Any]) -> list[Any]:
            kw = dict(zip(ordered_keys, arg_list))
            return list(as_tuple_fn(shadow_run(**kw), defn))

        op_id = f"fi:{defn.get('name', 'op')}:{hashlib.sha256(str(defn['reference']).encode()).hexdigest()[:12]}"
        sig = build_input_signature(op_id, ordered_args, seed=seed)
        cert = _cache_for_dir(cache_dir).get_or_create(sig, ordered_args, ref_outs, _shadow_eval, seed=seed)
        if cert.certified:
            aligned_cand = [
                c.to(r.device) if torch_mod.is_tensor(c) and torch_mod.is_tensor(r) else c
                for c, r in zip(outs_a, ref_outs)
            ]
            if not cert.accepts(aligned_cand):
                diag = cert.violation_summary(aligned_cand)
                errs.append(f"{prefix}certified_interval[A]: {diag}")
    except Exception:
        pass

    if (
        not errs
        and probes_enabled
        and estimate_shadow_bytes(ordered_args) <= 64 * 1024 * 1024
        and any(torch_mod.is_tensor(v) and v.is_floating_point() and v.ndim >= 2 for v in ordered_args)
    ):
        try:
            strided_views = build_adversarial_micro_views(ordered_args, include_extreme_row=False)
            with torch_mod.no_grad():
                ref_st = list(as_tuple_fn(ref_run(**dict(zip(ordered_keys, strided_views))), defn))
            ref_agrees = len(ref_st) == len(ref_outs) and all(
                (not r0.is_floating_point())
                or bool(torch_mod.isfinite(rs.float()).all() == torch_mod.isfinite(r0.float()).all())
                for rs, r0 in zip(ref_st, ref_outs)
                if torch_mod.is_tensor(rs) and torch_mod.is_tensor(r0)
            )
            if ref_agrees:
                cand_views = build_adversarial_micro_views(ordered_args, include_extreme_row=False)
                with torch_mod.no_grad():
                    cand_st = list(as_tuple_fn(cand_fn(**dict(zip(ordered_keys, cand_views))), defn))
                for idx_o, (co, ro) in enumerate(zip(cand_st, ref_st)):
                    if torch_mod.is_tensor(co) and torch_mod.is_tensor(ro) and ro.is_floating_point():
                        new_nan = torch_mod.isnan(co.float()) & ~torch_mod.isnan(ro.float())
                        if bool(new_nan.any().item()):
                            errs.append(
                                f"{prefix}nan_gap_strided_view[out{idx_o}]: candidate read NaN from padded outer stride gap"
                            )
                            break
            if not errs:
                inner_ref = build_inner_strided_micro_views(ordered_args)
                with torch_mod.no_grad():
                    ref_in_st = list(as_tuple_fn(ref_run(**dict(zip(ordered_keys, inner_ref))), defn))
                inner_agrees = len(ref_in_st) == len(ref_outs) and all(
                    (not r0.is_floating_point())
                    or bool(torch_mod.isfinite(rs.float()).all() == torch_mod.isfinite(r0.float()).all())
                    for rs, r0 in zip(ref_in_st, ref_outs)
                    if torch_mod.is_tensor(rs) and torch_mod.is_tensor(r0)
                )
                if inner_agrees:
                    inner_cand = build_inner_strided_micro_views(ordered_args)
                    with torch_mod.no_grad():
                        cand_in_st = list(as_tuple_fn(cand_fn(**dict(zip(ordered_keys, inner_cand))), defn))
                    for idx_o, (co, ro) in enumerate(zip(cand_in_st, ref_in_st)):
                        if torch_mod.is_tensor(co) and torch_mod.is_tensor(ro) and ro.is_floating_point():
                            if bool((torch_mod.isnan(co.float()) & ~torch_mod.isnan(ro.float())).any().item()):
                                errs.append(
                                    f"{prefix}nan_gap_inner_stride_view[out{idx_o}]: candidate read NaN from non-unit inner/cross-tensor stride gap"
                                )
                                break
            if not errs:
                prime_ref = build_prime_tail_micro_views(ordered_args)
                if prime_ref is not None:
                    with torch_mod.no_grad():
                        ref_pt = list(as_tuple_fn(ref_run(**dict(zip(ordered_keys, prime_ref))), defn))
                    prime_cand = build_prime_tail_micro_views(ordered_args)
                    if prime_cand is not None and len(ref_pt) == len(ref_outs):
                        with torch_mod.no_grad():
                            cand_pt = list(as_tuple_fn(cand_fn(**dict(zip(ordered_keys, prime_cand))), defn))
                        for idx_o, (co, ro) in enumerate(zip(cand_pt, ref_pt)):
                            if torch_mod.is_tensor(co) and torch_mod.is_tensor(ro) and ro.is_floating_point():
                                bad_nan = bool((torch_mod.isnan(co.float()) & ~torch_mod.isnan(ro.float())).any().item())
                                fin_m = torch_mod.isfinite(ro.float())
                                bad_val = bool(fin_m.any()) and (
                                    co.shape != ro.shape
                                    or not bool(torch_mod.allclose(co.float()[fin_m], ro.float()[fin_m], atol=2e-2, rtol=2e-2))
                                )
                                if bad_nan or bad_val:
                                    errs.append(
                                        f"{prefix}prime_tail_micro_view[out{idx_o}]: candidate failed unaligned prime-tail boundary probe"
                                    )
                                    break
        except Exception:
            pass
    return errs


def verify_atrex_certified_gate(
    prob: dict[str, Any],
    cand_fn: Callable[..., Any],
    as_tuple_fn: Callable[[Any], Any],
    init_kw: dict[str, Any],
    inputs_a: dict[str, Any],
    outs_a: list[Any],
    ref_outs_a: list[Any],
    *,
    label: str = "case1[A]",
    seed: int = 0,
    cache_dir: str = "",
) -> list[str]:
    """Run cached float64-shadow certified interval check + NaN-gap strided view probe for Atrex/KernelBench."""
    torch_mod = _try_import_torch()
    if not _certified_enabled() or not _is_real_torch(torch_mod) or not isinstance(prob, dict):
        return []
    pdir = str(prob.get("problem_dir") or "")
    ref_py = os.path.join(pdir, "reference.py") if pdir else ""
    if not ref_py or not os.path.isfile(ref_py) or not outs_a or len(outs_a) != len(ref_outs_a):
        return []
    if not any(torch_mod.is_tensor(t) and t.is_floating_point() for t in ref_outs_a):
        return []

    try:
        with open(ref_py, encoding="utf-8") as f:
            ref_src = f.read()
    except Exception:
        return []
    shadow_cls = _compile_promoted_shadow_fn(ref_src, "Model")
    if shadow_cls is None:
        return []

    ordered_keys = list(inputs_a.keys())
    ordered_args = [inputs_a[k] for k in ordered_keys]
    errs: list[str] = []
    try:
        dev = next((v.device for v in ordered_args if torch_mod.is_tensor(v)), torch_mod.device("cpu"))
        ref_on_dev = [r.to(dev) if torch_mod.is_tensor(r) else r for r in ref_outs_a]

        def _shadow_eval(arg_list: list[Any]) -> list[Any]:
            m = shadow_cls(**init_kw).to(dev).eval()
            kw = dict(zip(ordered_keys, arg_list))
            return list(as_tuple_fn(m(**kw)))

        op_id = f"atrex:{os.path.basename(os.path.normpath(pdir))}:{label}:{hashlib.sha256(ref_src.encode()).hexdigest()[:12]}"
        sig = build_input_signature(op_id, ordered_args, seed=seed)
        cert = _cache_for_dir(cache_dir).get_or_create(sig, ordered_args, ref_on_dev, _shadow_eval, seed=seed)
        if cert.certified:
            cand_on_dev = [c.to(dev) if torch_mod.is_tensor(c) else c for c in outs_a]
            if not cert.accepts(cand_on_dev):
                diag = cert.violation_summary(cand_on_dev)
                errs.append(f"{label} certified_interval: {diag}")
    except Exception:
        pass

    if (
        not errs
        and estimate_shadow_bytes(ordered_args) <= 64 * 1024 * 1024
        and any(torch_mod.is_tensor(v) and v.is_floating_point() and v.ndim >= 2 for v in ordered_args)
    ):
        try:
            ref_cls = prob.get("ref_cls")
            if callable(ref_cls):
                dev = next((v.device for v in ordered_args if torch_mod.is_tensor(v)), torch_mod.device("cpu"))
                ref_m = ref_cls(**init_kw).to(dev).eval()
                st_ref_views = build_adversarial_micro_views(ordered_args, include_extreme_row=False)
                with torch_mod.no_grad():
                    st_ref_outs = list(as_tuple_fn(ref_m(**dict(zip(ordered_keys, st_ref_views)))))
                st_cand_views = build_adversarial_micro_views(ordered_args, include_extreme_row=False)
                with torch_mod.no_grad():
                    st_cand_outs = list(as_tuple_fn(cand_fn(**dict(zip(ordered_keys, st_cand_views)))))
                for idx_o, (co, ro) in enumerate(zip(st_cand_outs, st_ref_outs)):
                    if torch_mod.is_tensor(co) and torch_mod.is_tensor(ro) and ro.is_floating_point():
                        if bool((torch_mod.isnan(co.float()) & ~torch_mod.isnan(ro.float())).any().item()):
                            errs.append(
                                f"{label}[strided_nan_gap][out{idx_o}]: candidate read NaN from padded outer stride gap"
                            )
                            break
                if not errs:
                    in_ref_views = build_inner_strided_micro_views(ordered_args)
                    with torch_mod.no_grad():
                        in_ref_outs = list(as_tuple_fn(ref_m(**dict(zip(ordered_keys, in_ref_views)))))
                    in_agrees = len(in_ref_outs) == len(ref_outs_a) and all(
                        (not r0.is_floating_point())
                        or bool(torch_mod.isfinite(rs.float()).all() == torch_mod.isfinite(r0.float()).all())
                        for rs, r0 in zip(in_ref_outs, ref_outs_a)
                        if torch_mod.is_tensor(rs) and torch_mod.is_tensor(r0)
                    )
                    if in_agrees:
                        in_cand_views = build_inner_strided_micro_views(ordered_args)
                        with torch_mod.no_grad():
                            in_cand_outs = list(as_tuple_fn(cand_fn(**dict(zip(ordered_keys, in_cand_views)))))
                        for idx_o, (co, ro) in enumerate(zip(in_cand_outs, in_ref_outs)):
                            if torch_mod.is_tensor(co) and torch_mod.is_tensor(ro) and ro.is_floating_point():
                                if bool((torch_mod.isnan(co.float()) & ~torch_mod.isnan(ro.float())).any().item()):
                                    errs.append(
                                        f"{label}[inner_stride_nan_gap][out{idx_o}]: candidate read NaN from non-unit inner/cross-tensor stride gap"
                                    )
                                    break
                if not errs:
                    pt_ref_views = build_prime_tail_micro_views(ordered_args)
                    if pt_ref_views is not None:
                        with torch_mod.no_grad():
                            pt_ref_outs = list(as_tuple_fn(ref_m(**dict(zip(ordered_keys, pt_ref_views)))))
                        pt_cand_views = build_prime_tail_micro_views(ordered_args)
                        if pt_cand_views is not None and len(pt_ref_outs) == len(ref_outs_a):
                            with torch_mod.no_grad():
                                pt_cand_outs = list(as_tuple_fn(cand_fn(**dict(zip(ordered_keys, pt_cand_views)))))
                            for idx_o, (co, ro) in enumerate(zip(pt_cand_outs, pt_ref_outs)):
                                if torch_mod.is_tensor(co) and torch_mod.is_tensor(ro) and ro.is_floating_point():
                                    bad_nan = bool((torch_mod.isnan(co.float()) & ~torch_mod.isnan(ro.float())).any().item())
                                    fin_m = torch_mod.isfinite(ro.float())
                                    bad_val = bool(fin_m.any()) and (
                                        co.shape != ro.shape
                                        or not bool(torch_mod.allclose(co.float()[fin_m], ro.float()[fin_m], atol=2e-2, rtol=2e-2))
                                    )
                                    if bad_nan or bad_val:
                                        errs.append(
                                            f"{label}[prime_tail_micro_view][out{idx_o}]: candidate failed unaligned prime-tail boundary probe"
                                        )
                                        break
        except Exception:
            pass
    return errs


def verify_polymorphic_certified_pair(
    ref_fn: Callable[..., Any],
    kwargs: dict[str, Any],
    cand_out: Any,
    want: Any,
    fallback_compare: Callable[..., tuple[bool, float]],
    atol: float = 1e-2,
    rtol: float = 1e-2,
    cache_dir: str = "",
) -> tuple[bool, float]:
    """Verify polymorphic adapter outputs with fallback tolerance first, then refine floating-point
    PyTorch tensor checks through cached `FastCertificate` intervals whenever `ref_fn` supports float64 lift.
    """
    ok, max_err = fallback_compare(cand_out, want, atol=atol, rtol=rtol)
    if not ok or not _certified_enabled():
        return ok, max_err
    torch_mod = _try_import_torch()
    if not _is_real_torch(torch_mod):
        return ok, max_err

    want_list = list(want) if isinstance(want, (list, tuple)) else [want]
    cand_list = list(cand_out) if isinstance(cand_out, (list, tuple)) else [cand_out]
    if len(want_list) != len(cand_list) or not all(torch_mod.is_tensor(t) for t in want_list):
        return ok, max_err
    if not any(t.is_floating_point() for t in want_list):
        return ok, max_err

    ordered_keys = list(kwargs.keys())
    ordered_args = [kwargs[k] for k in ordered_keys]
    if not any(torch_mod.is_tensor(a) and a.is_floating_point() for a in ordered_args):
        return ok, max_err

    try:
        def _shadow_eval(arg_list: list[Any]) -> list[Any]:
            out = ref_fn(**dict(zip(ordered_keys, arg_list)))
            return list(out) if isinstance(out, (list, tuple)) else [out]

        fn_name = getattr(ref_fn, "__qualname__", getattr(ref_fn, "__name__", "poly_ref"))
        sig = build_input_signature(f"poly:{fn_name}", ordered_args, seed=0)
        cert = _cache_for_dir(cache_dir).get_or_create(sig, ordered_args, want_list, _shadow_eval, seed=0)
        if cert.certified and not cert.accepts(cand_list):
            diag = cert.violation_summary(cand_list)
            return False, float(diag.get("max_interval_excess") or max_err or 1.0)
    except Exception:
        pass
    return ok, max_err
