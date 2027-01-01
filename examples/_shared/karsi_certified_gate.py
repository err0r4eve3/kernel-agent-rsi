"""Adapter-level T1 dynamic certified interval & NaN-gap strided probe gates.

Bridges `karsi_certified_check` (`CertifiedIntervalCache` + `build_adversarial_micro_views`)
into FlashInfer-Trace, Atrex/KernelBench, and Polymorphic MACA/CUDA/Triton adapters
with process-local + disk caching, graceful non-PyTorch fallback, and `KARSI_CERTIFIED_CHECK=0` opt-out.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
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
    is_out_of_memory,
    promote_reference_source_to_fp64,
)

_GLOBAL_CERT_CACHE = CertifiedIntervalCache(max_entries=64)
_DIR_CERT_CACHES: OrderedDict[str, CertifiedIntervalCache] = OrderedDict()
_SHADOW_FN_CACHE: OrderedDict[str, Any] = OrderedDict()
_REF_FN_CACHE: OrderedDict[str, Any] = OrderedDict()


def _is_real_torch(torch_mod: Any) -> bool:
    return (
        torch_mod is not None
        and not hasattr(torch_mod, "_mock_name")
        and callable(getattr(torch_mod, "is_tensor", None))
    )


def _certified_enabled() -> bool:
    return os.environ.get("KARSI_CERTIFIED_CHECK", "1").strip() not in ("0", "false", "False", "off")


def _compile_cached_fn(ref_source: str, entry_symbol: str, *, promote_fp64: bool) -> Any | None:
    cache = _SHADOW_FN_CACHE if promote_fp64 else _REF_FN_CACHE
    key = hashlib.sha256(f"{int(promote_fp64)}:{entry_symbol}:{ref_source}".encode("utf-8")).hexdigest()
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    try:
        src = promote_reference_source_to_fp64(ref_source) if promote_fp64 else ref_source
        ns: dict[str, Any] = {}
        exec(compile(src, "<karsi-cert-ref>", "exec"), ns)  # noqa: S102 - reference source from the trusted spec
        sym = ns.get(entry_symbol)
    except Exception:
        sym = None
    cache[key] = sym
    while len(cache) > 64:
        cache.popitem(last=False)
    return sym


def _compile_promoted_shadow_fn(ref_source: str, entry_symbol: str) -> Any | None:
    return _compile_cached_fn(ref_source, entry_symbol, promote_fp64=True)


def _cache_for_dir(cache_dir: str) -> CertifiedIntervalCache:
    if not cache_dir:
        return _GLOBAL_CERT_CACHE
    norm = os.path.abspath(cache_dir)
    cached = _DIR_CERT_CACHES.get(norm)
    if cached is not None:
        _DIR_CERT_CACHES.move_to_end(norm)
        return cached
    inst = CertifiedIntervalCache(max_entries=32, cache_dir=norm)
    _DIR_CERT_CACHES[norm] = inst
    while len(_DIR_CERT_CACHES) > 32:
        _DIR_CERT_CACHES.popitem(last=False)
    return inst


def _certificate(
    cache_dir: str,
    op_id: str,
    args: list[Any],
    ref_outs: list[Any],
    shadow_fn: Callable[..., Any],
    seed: int,
    label: str,
    make_room: Callable[[], None] | None = None,
) -> Any:
    """The certificate of one workload, from the cache or new. Each attempt that gives none is named on stderr: without
    it the tolerance decides alone, and nothing in the verdict shows that."""
    cache = _cache_for_dir(cache_dir)
    known, started = cache.misses, time.perf_counter()
    torch_mod = _try_import_torch()
    dev = next((a.device for a in args if torch_mod.is_tensor(a)), None)

    def on_device() -> tuple[str, list[Any]]:
        refs = [r.to(dev) if dev is not None and torch_mod.is_tensor(r) else r for r in ref_outs]
        return build_input_signature(op_id, args, seed=seed), refs

    placed = None
    try:
        placed = on_device()
    except Exception as exc:
        if make_room is None or not is_out_of_memory(str(exc)):
            raise
    if placed is None:  # outside the handler: the exception keeps the tensors of its frame alive
        make_room()
        placed = on_device()
    key, refs = placed
    cert = cache.get_or_create(key, args, refs, shadow_fn, seed=seed, make_room=make_room)
    if cache.misses > known and not cert.certified:
        why = cert.error or "the reference output is outside it"
        sys.stderr.write(f"{label} certified interval missing ({why}) in {time.perf_counter() - started:.1f} s\n")
    return cert


def _align_cand_to_cert(torch_mod: Any, outs_a: list[Any], cert: Any, ref_outs: list[Any]) -> list[Any]:
    out: list[Any] = []
    for c, it, r in zip(outs_a, cert.items, ref_outs):
        target = it[3] if isinstance(it, tuple) and len(it) >= 4 and torch_mod.is_tensor(it[3]) else r
        out.append(c.to(target.device) if torch_mod.is_tensor(c) and torch_mod.is_tensor(target) else c)
    return out


def _first_new_nan_idx(torch_mod: Any, cand_outs: list[Any], ref_outs: list[Any]) -> int | None:
    for idx_o, (co, ro) in enumerate(zip(cand_outs, ref_outs)):
        if torch_mod.is_tensor(co) and torch_mod.is_tensor(ro) and ro.is_floating_point():
            if bool((torch_mod.isnan(co.float()) & ~torch_mod.isnan(ro.float())).any().item()):
                return idx_o
    return None


def _finite_mask_agrees(torch_mod: Any, probe_ref: list[Any], base_ref: list[Any]) -> bool:
    return len(probe_ref) == len(base_ref) and all(
        (not r0.is_floating_point())
        or bool(torch_mod.isfinite(rs.float()).all() == torch_mod.isfinite(r0.float()).all())
        for rs, r0 in zip(probe_ref, base_ref)
        if torch_mod.is_tensor(rs) and torch_mod.is_tensor(r0)
    )


def _run_micro_view_probes(
    torch_mod: Any,
    ordered_keys: list[str],
    ordered_args: list[Any],
    base_ref_outs: list[Any],
    eval_ref: Callable[[list[Any]], list[Any]],
    eval_cand: Callable[[list[Any]], list[Any]],
    outer_fmt: str,
    inner_fmt: str,
    prime_fmt: str,
    *,
    require_outer_agree: bool,
) -> list[str]:
    if estimate_shadow_bytes(ordered_args) > 64 * 1024 * 1024:
        return []
    if not any(torch_mod.is_tensor(v) and v.is_floating_point() and v.ndim >= 2 for v in ordered_args):
        return []
    try:
        st_ref = eval_ref(build_adversarial_micro_views(ordered_args, include_extreme_row=False))
        if (not require_outer_agree) or _finite_mask_agrees(torch_mod, st_ref, base_ref_outs):
            st_cand = eval_cand(build_adversarial_micro_views(ordered_args, include_extreme_row=False))
            bad_idx = _first_new_nan_idx(torch_mod, st_cand, st_ref)
            if bad_idx is not None:
                return [outer_fmt.format(idx=bad_idx)]

        in_ref = eval_ref(build_inner_strided_micro_views(ordered_args))
        if _finite_mask_agrees(torch_mod, in_ref, base_ref_outs):
            in_cand = eval_cand(build_inner_strided_micro_views(ordered_args))
            bad_idx = _first_new_nan_idx(torch_mod, in_cand, in_ref)
            if bad_idx is not None:
                return [inner_fmt.format(idx=bad_idx)]

        pt_ref_views = build_prime_tail_micro_views(ordered_args)
        pt_cand_views = build_prime_tail_micro_views(ordered_args) if pt_ref_views is not None else None
        if pt_ref_views is not None and pt_cand_views is not None:
            pt_ref = eval_ref(pt_ref_views)
            if len(pt_ref) == len(base_ref_outs):
                pt_cand = eval_cand(pt_cand_views)
                for idx_o, (co, ro) in enumerate(zip(pt_cand, pt_ref)):
                    if torch_mod.is_tensor(co) and torch_mod.is_tensor(ro) and ro.is_floating_point():
                        bad_nan = bool((torch_mod.isnan(co.float()) & ~torch_mod.isnan(ro.float())).any().item())
                        fin_m = torch_mod.isfinite(ro.float())
                        bad_val = bool(fin_m.any()) and (
                            co.shape != ro.shape
                            or not bool(torch_mod.allclose(co.float()[fin_m], ro.float()[fin_m], atol=2e-2, rtol=2e-2))
                        )
                        if bad_nan or bad_val:
                            return [prime_fmt.format(idx=idx_o)]
    except Exception:
        pass
    return []


def verify_flashinfer_certified_gate(
    defn: dict[str, Any],
    inputs: dict[str, Any],
    set_a: dict[str, Any],
    outs_a: list[Any],
    cand_fn: Callable[..., Any],
    as_tuple_fn: Callable[[Any, dict[str, Any]], Any],
    *,
    ref_outs_a: list[Any] | None = None,
    seed: int = 0,
    cache_dir: str = "",
    allow_atomic: bool = False,
    probes_enabled: bool = True,
    prefix: str = "",
    make_room: Callable[[], None] | None = None,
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
    base_map = {**inputs, **set_a}
    ordered_keys = [k for k in in_keys if k in base_map]
    ordered_args = [base_map[k] for k in ordered_keys]
    if len(ordered_args) != len(in_keys):
        return []

    ref_src = str(defn["reference"])
    shadow_run = _compile_promoted_shadow_fn(ref_src, "run")
    ref_run = _compile_cached_fn(ref_src, "run", promote_fp64=False)
    if not callable(shadow_run) or not callable(ref_run):
        return []

    errs: list[str] = []
    ref_outs: list[Any] = []
    try:
        if ref_outs_a:
            ref_outs = list(ref_outs_a)
        else:
            with torch_mod.no_grad():
                ref_kw0 = {k: (v.clone() if torch_mod.is_tensor(v) else v) for k, v in zip(ordered_keys, ordered_args)}
                ref_outs = list(as_tuple_fn(ref_run(**ref_kw0), defn))

        def _shadow_eval(arg_list: list[Any]) -> list[Any]:
            return list(as_tuple_fn(shadow_run(**dict(zip(ordered_keys, arg_list))), defn))

        op_id = f"fi:{defn.get('name', 'op')}:{hashlib.sha256(ref_src.encode()).hexdigest()[:12]}"
        cert = _certificate(cache_dir, op_id, ordered_args, ref_outs, _shadow_eval, seed, f"{prefix}[A]", make_room)
        if cert.certified:
            aligned_cand = _align_cand_to_cert(torch_mod, outs_a, cert, ref_outs)
            if not cert.accepts(aligned_cand):
                diag = cert.violation_summary(aligned_cand)
                errs.append(f"{prefix}certified_interval[A]: {diag}")
    except Exception as exc:
        sys.stderr.write(f"{prefix}[A] certified interval did not run: {type(exc).__name__}: {str(exc)[:160]}\n")

    if not errs and probes_enabled and ref_outs:
        def _eval_fi_ref(views: list[Any]) -> list[Any]:
            with torch_mod.no_grad():
                return list(as_tuple_fn(ref_run(**dict(zip(ordered_keys, views))), defn))

        def _eval_fi_cand(views: list[Any]) -> list[Any]:
            with torch_mod.no_grad():
                return list(as_tuple_fn(cand_fn(**dict(zip(ordered_keys, views))), defn))

        errs.extend(
            _run_micro_view_probes(
                torch_mod,
                ordered_keys,
                ordered_args,
                ref_outs,
                _eval_fi_ref,
                _eval_fi_cand,
                f"{prefix}nan_gap_strided_view[out{{idx}}]: candidate read NaN from padded outer stride gap",
                f"{prefix}nan_gap_inner_stride_view[out{{idx}}]: candidate read NaN from non-unit inner/cross-tensor stride gap",
                f"{prefix}prime_tail_micro_view[out{{idx}}]: candidate failed unaligned prime-tail boundary probe",
                require_outer_agree=True,
            )
        )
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
    make_room: Callable[[], None] | None = None,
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
    dev = next((v.device for v in ordered_args if torch_mod.is_tensor(v)), torch_mod.device("cpu"))
    try:
        def _shadow_eval(arg_list: list[Any]) -> list[Any]:
            m = shadow_cls(**init_kw).to(dev).eval()
            return list(as_tuple_fn(m(**dict(zip(ordered_keys, arg_list)))))

        op_id = f"atrex:{os.path.basename(os.path.normpath(pdir))}:{label}:{init_kw}:{hashlib.sha256(ref_src.encode()).hexdigest()[:12]}"
        cert = _certificate(cache_dir, op_id, ordered_args, ref_outs_a, _shadow_eval, seed, label, make_room)
        if cert.certified:
            cand_on_dev = _align_cand_to_cert(torch_mod, outs_a, cert, ref_outs_a)
            if not cert.accepts(cand_on_dev):
                diag = cert.violation_summary(cand_on_dev)
                errs.append(f"{label} certified_interval: {diag}")
    except Exception as exc:
        sys.stderr.write(f"{label} certified interval did not run: {type(exc).__name__}: {str(exc)[:160]}\n")

    ref_cls = prob.get("ref_cls")
    if not errs and callable(ref_cls):
        ref_m = None
        try:
            ref_m = ref_cls(**init_kw).to(dev).eval()
        except Exception:
            ref_m = None
        if ref_m is not None:
            def _eval_ax_ref(views: list[Any]) -> list[Any]:
                with torch_mod.no_grad():
                    return list(as_tuple_fn(ref_m(**dict(zip(ordered_keys, views)))))

            def _eval_ax_cand(views: list[Any]) -> list[Any]:
                with torch_mod.no_grad():
                    return list(as_tuple_fn(cand_fn(**dict(zip(ordered_keys, views)))))

            errs.extend(
                _run_micro_view_probes(
                    torch_mod,
                    ordered_keys,
                    ordered_args,
                    ref_outs_a,
                    _eval_ax_ref,
                    _eval_ax_cand,
                    f"{label}[strided_nan_gap][out{{idx}}]: candidate read NaN from padded outer stride gap",
                    f"{label}[inner_stride_nan_gap][out{{idx}}]: candidate read NaN from non-unit inner/cross-tensor stride gap",
                    f"{label}[prime_tail_micro_view][out{{idx}}]: candidate failed unaligned prime-tail boundary probe",
                    require_outer_agree=False,
                )
            )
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
        eff_dir = cache_dir or os.environ.get("KARSI_SHARED_CACHE_ROOT", "")
        cert = _certificate(eff_dir, f"poly:{fn_name}", ordered_args, want_list, _shadow_eval, 0, fn_name)
        if cert.certified:
            aligned = _align_cand_to_cert(torch_mod, cand_list, cert, want_list)
            if not cert.accepts(aligned):
                diag = cert.violation_summary(aligned)
                return False, float(diag.get("max_interval_excess") or max_err or 1.0)
    except Exception as exc:
        sys.stderr.write(f"{getattr(ref_fn, '__name__', 'poly_ref')} certified interval did not run: {type(exc).__name__}: {str(exc)[:160]}\n")
    return ok, max_err
