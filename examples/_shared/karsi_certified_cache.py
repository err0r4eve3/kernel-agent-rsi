"""Memoized certificate caches and reference compilers for `karsi_certified_gate`."""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from typing import Any, Callable

from karsi_certified_check import (
    CertifiedIntervalCache,
    promote_reference_source_to_fp64,
)

_GLOBAL_CERT_CACHE = CertifiedIntervalCache(max_entries=64)
_DIR_CERT_CACHES: OrderedDict[str, CertifiedIntervalCache] = OrderedDict()
_SHADOW_FN_CACHE: OrderedDict[str, Any] = OrderedDict()
_REF_FN_CACHE: OrderedDict[str, Any] = OrderedDict()


def compile_cached_fn(ref_source: str, entry_symbol: str, *, promote_fp64: bool) -> Any | None:
    cache = _SHADOW_FN_CACHE if promote_fp64 else _REF_FN_CACHE
    key = hashlib.sha256(f"{int(promote_fp64)}:{entry_symbol}:{ref_source}".encode("utf-8")).hexdigest()
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    try:
        src = promote_reference_source_to_fp64(ref_source) if promote_fp64 else ref_source
        ns: dict[str, Any] = {}
        exec(compile(src, "<karsi-cert-ref>", "exec"), ns)
        sym = ns.get(entry_symbol)
    except Exception:
        sym = None
    cache[key] = sym
    while len(cache) > 64:
        cache.popitem(last=False)
    return sym


def cert_cache_for_dir(cache_dir: str) -> CertifiedIntervalCache:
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


def resolve_fi_ref_outs(
    torch_mod: Any,
    defn: dict[str, Any],
    ref_run: Any,
    as_tuple_fn: Callable[[Any, dict[str, Any]], Any],
    ordered_keys: list[str],
    ordered_args: list[Any],
    ref_outs_a: list[Any] | None,
) -> list[Any]:
    dev = next((v.device for v in ordered_args if torch_mod.is_tensor(v)), torch_mod.device("cpu"))
    if ref_outs_a:
        return [r.to(dev) if torch_mod.is_tensor(r) else r for r in ref_outs_a]
    with torch_mod.no_grad():
        ref_kw0 = {k: (v.clone() if torch_mod.is_tensor(v) else v) for k, v in zip(ordered_keys, ordered_args)}
        return list(as_tuple_fn(ref_run(**ref_kw0), defn))


def align_cand_to_cert(torch_mod: Any, outs_a: list[Any], cert: Any, ref_outs: list[Any]) -> list[Any]:
    out: list[Any] = []
    for c, it, r in zip(outs_a, cert.items, ref_outs):
        target = it[3] if isinstance(it, tuple) and len(it) >= 4 and torch_mod.is_tensor(it[3]) else r
        out.append(c.to(target.device) if torch_mod.is_tensor(c) and torch_mod.is_tensor(target) else c)
    return out
