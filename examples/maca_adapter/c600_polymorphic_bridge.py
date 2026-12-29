#!/usr/bin/env python3
"""Polymorphic three-mode benchmark bridge for unknown C600 / MACA evaluation suites.

Reads one `benchmark_manifest.json` and adapts any of three layouts without modifying Go/Rust:
  1. `python_dir`    — Python module directory with callable entry/reference functions
  2. `cpp_extension` — setup.py / native C++/MACA `.so` extension build + ExtensionFileLoader
  3. `json_trace`    — FlashInfer-Trace-style JSON/JSONL workload manifest

Subcommands match the standard adapter contract: inspect | compile | check-multi | bench-multi | profile.
Pure-stdlib at import time; real `torch`/`mxcc` are used when present on the target machine.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_SHARED_DIR = str(Path(__file__).resolve().parent.parent / "_shared")
if _SHARED_DIR not in sys.path:
    sys.path.insert(0, _SHARED_DIR)

from karsi_native_cpp import (  # noqa: E402
    build_native_flags,
    extract_native_resource_summary,
    load_extension_artifact,
    measure_hot_path_allocs,
    strip_eval_secrets,
)
from karsi_py_eval import (
    alloc_clean_l2_flush,
    exact_median_us,
    flush_l2_readonly,
    measure_synchronized_wall_us,
    preload_gpu_steady,
    queue_stream_busy_guard,
)

VALID_MODES = ("python_dir", "cpp_extension", "json_trace")


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path).resolve()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    mode = str(data.get("mode") or "").strip()
    if mode not in VALID_MODES:
        raise ValueError(f"unsupported manifest mode {mode!r}; expected one of {VALID_MODES}")
    data["_manifest_dir"] = str(manifest_path.parent)
    data["_manifest_path"] = str(manifest_path)
    return data


def _resolve_rel(manifest: dict[str, Any], rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute():
        return p
    return Path(manifest["_manifest_dir"]) / p


def _parse_case_ids(cases_arg: str, available: list[dict[str, Any]]) -> list[int]:
    if not cases_arg or cases_arg.strip().lower() == "all":
        return [int(c["id"]) for c in available]
    return [int(tok.strip()) for tok in cases_arg.split(",") if tok.strip()]


def load_cases(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    mode = manifest["mode"]
    if mode == "json_trace":
        cfg = manifest["json_trace"]
        tpath = _resolve_rel(manifest, cfg["trace_path"])
        raw = tpath.read_text(encoding="utf-8").strip()
        items: list[dict[str, Any]] = []
        if tpath.suffix.lower() == ".jsonl":
            for idx, ln in enumerate(raw.splitlines(), start=1):
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                items.append(
                    {
                        "id": int(obj.get("id", idx)),
                        "label": str(obj.get("label") or f"trace_{idx}"),
                        "args": obj.get("axes") or obj.get("args") or {},
                    }
                )
        else:
            parsed = json.loads(raw)
            rows = parsed.get("workloads") if isinstance(parsed, dict) else parsed
            for idx, obj in enumerate(rows or [], start=1):
                items.append(
                    {
                        "id": int(obj.get("id", idx)),
                        "label": str(obj.get("label") or obj.get("uuid") or f"trace_{idx}"),
                        "args": obj.get("axes") or obj.get("args") or {},
                    }
                )
        limit = int(cfg.get("case_limit") or 0)
        return items[:limit] if limit > 0 else items
    return list(manifest[mode].get("cases") or [])


def _load_py_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load python module {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compare_values(got: Any, want: Any, atol: float = 1e-2, rtol: float = 1e-2) -> tuple[bool, float]:
    if isinstance(got, (int, float)) and isinstance(want, (int, float)):
        diff = abs(float(got) - float(want))
        tol = atol + rtol * abs(float(want))
        return diff <= tol, diff
    if isinstance(got, (list, tuple)) and isinstance(want, (list, tuple)):
        if len(got) != len(want):
            return False, float("inf")
        max_diff = 0.0
        for g, w in zip(got, want):
            ok, d = _compare_values(g, w, atol=atol, rtol=rtol)
            max_diff = max(max_diff, d)
            if not ok:
                return False, max_diff
        return True, max_diff
    try:
        import torch  # type: ignore

        if torch.is_tensor(got) and torch.is_tensor(want):
            diff = float((got.float() - want.float()).abs().max().item())
            ok = bool(torch.allclose(got.float(), want.float(), atol=atol, rtol=rtol))
            return ok, diff
    except Exception:
        pass
    return got == want, (0.0 if got == want else float("inf"))


def _resolve_callable(manifest: dict[str, Any], source_path: str | None, artifact_path: str | None):
    mode = manifest["mode"]
    if mode == "cpp_extension":
        cfg = manifest["cpp_extension"]
        sym = str(cfg.get("symbol_fn") or "forward")
        target = Path(artifact_path) if artifact_path else None
        if target and target.is_file() and target.suffix == ".json":
            meta = json.loads(target.read_text(encoding="utf-8"))
            if meta.get("so_path"):
                target = Path(meta["so_path"])
        if target and target.is_file() and target.suffix in (".so", "", ".py"):
            if target.suffix == ".py":
                mod = _load_py_module(target, "karsi_poly_cpp_wrap")
                return getattr(mod, sym), getattr(mod, cfg.get("reference_fn", "reference"), None)
            mod = load_extension_artifact(str(target), "karsi_poly_cpp_ext")
            return getattr(mod, sym), None
        raise RuntimeError(f"cpp_extension artifact missing or unreadable: {artifact_path}")

    cfg = manifest[mode]
    entry_fn = str(cfg.get("entry_fn") or "run")
    ref_fn_name = str(cfg.get("reference_fn") or "reference")
    cand_path = Path(source_path) if source_path else _resolve_rel(manifest, cfg["module_path"])
    mod = _load_py_module(cand_path, f"karsi_poly_{mode}_cand")
    ref_fn = getattr(mod, ref_fn_name, None)
    if ref_fn is None and cfg.get("module_path"):
        ref_mod = _load_py_module(_resolve_rel(manifest, cfg["module_path"]), f"karsi_poly_{mode}_ref")
        ref_fn = getattr(ref_mod, ref_fn_name, None)
    return getattr(mod, entry_fn), ref_fn


def cmd_inspect(manifest: dict[str, Any], args: argparse.Namespace) -> int:
    cases = load_cases(manifest)
    selected = _parse_case_ids(args.cases, cases)
    by_id = {int(c["id"]): c for c in cases}
    out = {
        "schema": "karsi-polymorphic-inspect/v1",
        "name": manifest.get("name"),
        "mode": manifest["mode"],
        "backend": manifest.get("backend", "maca"),
        "arch_target": manifest.get("arch_target", "xcore1500"),
        "cold_flush_bytes": int(manifest.get("cold_flush_bytes", 16 * 1024 * 1024)),
        "recommended_flags": build_native_flags(
            backend=manifest.get("backend", "maca"),
            arch_target=manifest.get("arch_target", "xcore1500"),
        )["extra_cuda_cflags"],
        "cases": [by_id[cid] for cid in selected if cid in by_id],
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def cmd_compile(manifest: dict[str, Any], args: argparse.Namespace) -> int:
    mode = manifest["mode"]
    out_path = Path(args.artifact).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_text = ""
    so_path = ""
    so_sha256 = ""
    src_sha = ""
    if args.source and Path(args.source).is_file():
        src_sha = _sha256_file(Path(args.source))

    if mode == "cpp_extension":
        cfg = manifest["cpp_extension"]
        build_cmd = list(cfg.get("build_cmd") or ["python3", "setup.py", "build_ext", "--inplace"])
        cwd = Path(manifest["_manifest_dir"])
        env = strip_eval_secrets()
        env.update(build_native_flags(manifest.get("backend", "maca"), manifest.get("arch_target", "xcore1500"))["env"])
        cache_tag = src_sha[:16] if src_sha else "default"
        env.setdefault("TORCH_EXTENSIONS_DIR", str(out_path.parent / f"torch_ext_{cache_tag}"))
        if args.source:
            env["KARSI_CANDIDATE_SOURCE"] = str(Path(args.source).resolve())
        proc = subprocess.run(build_cmd, cwd=str(cwd), env=env, capture_output=True, text=True, check=False)
        log_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0:
            print(json.dumps({"ok": False, "error": "build_failed", "log_tail": log_text[-2000:]}))
            return proc.returncode
        matches = sorted(glob.glob(str(cwd / cfg.get("artifact_glob", "build/*.so"))))
        raw_so = ""
        if matches:
            raw_so = matches[-1]
        elif args.source and Path(args.source).suffix == ".so":
            raw_so = str(Path(args.source).resolve())
        if raw_so and Path(raw_so).is_file():
            private_so = out_path.parent / f"ext_{cache_tag}.so"
            if Path(raw_so).resolve() != private_so.resolve():
                shutil.copy2(raw_so, private_so)
            so_path = str(private_so)
            so_sha256 = _sha256_file(private_so)
    else:
        cand_path = Path(args.source).resolve() if args.source else _resolve_rel(manifest, manifest[mode]["module_path"])
        src_sha = _sha256_file(cand_path)
        _load_py_module(cand_path, "karsi_poly_compile_check")

    resources = extract_native_resource_summary(
        log_text,
        backend=manifest.get("backend", "maca"),
    )
    meta = {
        "schema": "karsi-polymorphic-artifact/v1",
        "mode": mode,
        "source_sha256": src_sha,
        "so_path": so_path,
        "so_sha256": so_sha256,
        "resources": resources,
    }
    out_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    out_path.with_suffix(out_path.suffix + ".resources.json").write_text(
        json.dumps(resources, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(meta, sort_keys=True))
    return 0


def cmd_check_multi(manifest: dict[str, Any], args: argparse.Namespace) -> int:
    cases = load_cases(manifest)
    selected = set(_parse_case_ids(args.cases, cases))
    cand_fn, ref_fn = _resolve_callable(manifest, args.source, args.artifact)
    results = []
    all_ok = True
    hot_path_allocs = None
    for idx, c in enumerate(cases):
        cid = int(c["id"])
        if cid not in selected:
            continue
        kwargs = dict(c.get("args") or {})
        got = cand_fn(**kwargs)
        if ref_fn is not None:
            want = ref_fn(**kwargs)
            ok, max_err = _compare_values(got, want, atol=args.atol, rtol=args.rtol)
        else:
            ok, max_err = (got is not None), 0.0
        row: dict[str, Any] = {"case": cid, "label": c.get("label", ""), "passed": ok, "max_err": max_err}
        measured_allocs = measure_hot_path_allocs(cand_fn, kwargs)
        if measured_allocs is not None:
            row["hot_path_allocs"] = measured_allocs
            if hot_path_allocs is None or measured_allocs > hot_path_allocs:
                hot_path_allocs = measured_allocs
            if measured_allocs > 0:
                ok = False
                row["passed"] = False
                row["error"] = "graph_unsafe_hot_path_alloc"
        all_ok = all_ok and ok
        results.append(row)
    payload: dict[str, Any] = {"passed": all_ok, "mode": manifest["mode"], "results": results}
    if hot_path_allocs is not None:
        payload["hot_path_allocs"] = hot_path_allocs
    print(json.dumps(payload, sort_keys=True))
    return 0 if all_ok else 1


def cmd_bench_multi(manifest: dict[str, Any], args: argparse.Namespace) -> int:
    cases = load_cases(manifest)
    selected = set(_parse_case_ids(args.cases, cases))
    cand_fn, _ = _resolve_callable(manifest, args.source, args.artifact)
    samples = max(1, int(args.samples))
    cold = (args.timing_mode or "cold") != "warm"
    default_flush = int(manifest.get("cold_flush_bytes", 16 * 1024 * 1024))
    eff_flush_bytes = 0 if not cold else int(args.flush_bytes or default_flush)

    torch_mod = None
    has_gpu = False
    try:
        import torch as _torch

        if hasattr(_torch, "cuda") and _torch.cuda.is_available():
            torch_mod = _torch
            has_gpu = True
    except Exception:
        has_gpu = False

    flush_buf = None
    flush_sink = None
    if has_gpu:
        flush_buf, flush_sink = alloc_clean_l2_flush(max(eff_flush_bytes, 4096), device="cuda", torch_mod=torch_mod)
    elif cold and eff_flush_bytes > 0:
        cpu_flush = memoryview(bytes([1]) * min(eff_flush_bytes, 16 * 1024 * 1024))
    else:
        cpu_flush = None

    rows = []
    for c in cases:
        cid = int(c["id"])
        if cid not in selected:
            continue
        kwargs = dict(c.get("args") or {})
        flushes = 0
        if has_gpu and torch_mod is not None:
            with torch_mod.no_grad():
                cand_fn(**kwargs)
                cand_fn(**kwargs)
                torch_mod.cuda.synchronize()
                ev_pairs = [
                    (torch_mod.cuda.Event(enable_timing=True), torch_mod.cuda.Event(enable_timing=True))
                    for _ in range(samples)
                ]
                preload_gpu_steady(
                    flush_buf,
                    flush_sink,
                    rewarm_fn=(None if cold else (lambda kw=kwargs: cand_fn(**kw))),
                    torch_mod=torch_mod,
                )
                for ev0, ev1 in ev_pairs:
                    if cold and eff_flush_bytes > 0:
                        flush_l2_readonly(flush_buf, flush_sink, torch_mod=torch_mod)
                        flushes += 1
                    else:
                        queue_stream_busy_guard(torch_mod=torch_mod)
                    ev0.record()
                    cand_fn(**kwargs)
                    ev1.record()
                torch_mod.cuda.synchronize()
                times_us = [float(ev0.elapsed_time(ev1)) * 1000.0 for ev0, ev1 in ev_pairs]
                med_us = exact_median_us(times_us)
                wall_us = measure_synchronized_wall_us(
                    lambda kw=kwargs: cand_fn(**kw),
                    cold=(cold and eff_flush_bytes > 0),
                    flush_buf=flush_buf,
                    sink=flush_sink,
                    reps=samples,
                    est_gpu_us=med_us,
                    torch_mod=torch_mod,
                )
        else:
            cand_fn(**kwargs)  # warmup
            times_us = []
            for _ in range(samples):
                if cold and cpu_flush is not None:
                    _ = sum(cpu_flush[::64])
                    flushes += 1
                t0 = time.perf_counter()
                cand_fn(**kwargs)
                times_us.append((time.perf_counter() - t0) * 1e6)
            med_us = exact_median_us(times_us)
            wall_us = med_us
        rows.append(
            {
                "case": cid,
                "label": c.get("label", ""),
                "median_us": round(med_us, 3),
                "gpu_event_us": round(med_us, 3),
                "wall_us": round(wall_us, 3),
                "samples_us": [round(x, 3) for x in times_us],
                "flush_bytes": eff_flush_bytes,
                "pre_call_flushes": flushes,
            }
        )
    print(json.dumps({"mode": manifest["mode"], "results": rows}, sort_keys=True))
    return 0


def cmd_profile(manifest: dict[str, Any], args: argparse.Namespace) -> int:
    resources = {}
    if args.artifact:
        rpath = Path(args.artifact).with_suffix(Path(args.artifact).suffix + ".resources.json")
        if rpath.is_file():
            resources = json.loads(rpath.read_text(encoding="utf-8"))
        elif Path(args.artifact).is_file() and Path(args.artifact).suffix == ".json":
            resources = json.loads(Path(args.artifact).read_text(encoding="utf-8")).get("resources", {})
    if args.ir_file and Path(args.ir_file).is_file():
        ir_text = Path(args.ir_file).read_text(encoding="utf-8", errors="ignore")
        resources = extract_native_resource_summary(
            "", ir_text=ir_text, backend=manifest.get("backend", "maca")
        )
    print(
        json.dumps(
            {
                "schema": "karsi-polymorphic-profile/v1",
                "mode": manifest["mode"],
                "backend": manifest.get("backend", "maca"),
                "resources": resources,
            },
            sort_keys=True,
        )
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="C600 polymorphic three-mode benchmark bridge")
    ap.add_argument("action", choices=["inspect", "compile", "check-multi", "bench-multi", "profile"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--source", default="")
    ap.add_argument("--artifact", default="")
    ap.add_argument("--cases", default="all")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--flush-bytes", type=int, default=0)
    ap.add_argument("--timing-mode", default="cold")
    ap.add_argument("--atol", type=float, default=1e-2)
    ap.add_argument("--rtol", type=float, default=1e-2)
    ap.add_argument("--ir-file", default="")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = load_manifest(args.manifest)
    dispatch = {
        "inspect": cmd_inspect,
        "compile": cmd_compile,
        "check-multi": cmd_check_multi,
        "bench-multi": cmd_bench_multi,
        "profile": cmd_profile,
    }
    return dispatch[args.action](manifest, args)


if __name__ == "__main__":
    raise SystemExit(main())
