"""Process-isolated ABBA/BAAB paired micro-benchmark runner.

Two kernel modules loaded into the same Python/GPU process can perturb each
other's device-code layout, allocator alignment, and cache placement. This
runner isolates every timing run in its own subprocess (one source, one case
per process), verifies native code identity during preflight, checks optional
per-call L2 cold flushes, brackets each process with a pluggable GPU monitor,
and evaluates results through the 7-state verdict engine.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

from .gpu_monitor import (
    get_monitor,
    make_environment_protocol,
    record_environment_reading,
)
from .verdict import (
    COLD_SCHEMA,
    DEFAULT_COLD_FLUSH_BYTES,
    evaluate_results,
    render_verdict_markdown,
)


def balanced_order(procs: int) -> list[int]:
    """Generate a balanced ABBA/BAAB schedule for ``procs`` pairs (0=control, 1=candidate)."""
    if procs < 2:
        raise ValueError("procs must be >= 2 for paired benchmarking")
    pattern = [0, 1, 1, 0, 1, 0, 0, 1]
    repeated = pattern * ((procs + 3) // 4)
    return repeated[: 2 * procs]


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_module(path: str | Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Python module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source_cache_dir(base_dir: Path, source_sha: str) -> Path:
    cache = base_dir / f"cache-{source_sha[:16]}"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def measure_one_worker(
    *,
    adapter_path: str | Path,
    source_path: str | Path,
    case: int,
    samples: int,
    mode: str,
    seed: int,
    timing_mode: str,
    monitor_name: str,
    device_index: int,
    flush_bytes: int,
    evidence_dir: str | Path,
    cache_root: str | Path,
    preflight_only: bool = False,
) -> dict[str, Any]:
    """Execute one isolated measurement for a single ``(source, case)`` pair."""
    ev_dir = Path(evidence_dir)
    ev_dir.mkdir(parents=True, exist_ok=True)
    source_sha = sha256_file(source_path)
    cache_dir = _source_cache_dir(Path(cache_root), source_sha)
    os.environ["KERNEL_OPT_CACHE_DIR"] = str(cache_dir)

    adapter = _load_module(adapter_path, "kernel_agent_rsi_adapter")
    inputs = adapter.make_inputs(case, mode=mode, seed=seed)

    native_sig: str | None = None
    if hasattr(adapter, "compile_identity"):
        native_sig = str(adapter.compile_identity(str(source_path), case))

    # Correctness check runs inside the isolated process before timing.
    ok = bool(adapter.check_correct(str(source_path), case, inputs))

    env_proto = make_environment_protocol(monitor_name)
    cold_proto: dict[str, Any] | None = None
    samples_us: list[float] = []

    if not preflight_only:
        monitor = get_monitor(monitor_name, device_index=device_index)
        record_environment_reading(env_proto, monitor, "before_percent")
        if timing_mode == "cold" and not hasattr(adapter, "flush_l2"):
            raise RuntimeError("timing_mode='cold' requires adapter to implement flush_l2(flush_bytes)")
        flushes = 0
        for _ in range(samples):
            if timing_mode == "cold":
                adapter.flush_l2(flush_bytes)
                flushes += 1
            t_us = float(adapter.time_once_us(str(source_path), case, inputs))
            samples_us.append(t_us)
        record_environment_reading(env_proto, monitor, "after_percent")
        if timing_mode == "cold":
            cold_proto = {
                "schema": COLD_SCHEMA,
                "flush_bytes": flush_bytes,
                "samples": len(samples_us),
                "pre_call_flushes": flushes,
                "aggregation": "median",
            }

    record = {
        "case": case,
        "source_path": str(Path(source_path).resolve()),
        "source_sha256": source_sha,
        "cache_dir": str(cache_dir.resolve()),
        "native_signature": native_sig,
        "correct": ok,
        "timing_mode": timing_mode,
        "environment_protocol": env_proto,
        "cold_protocol": cold_proto,
        "samples_us": samples_us,
        "median_us": statistics.median(samples_us) if samples_us else None,
        "preflight_only": preflight_only,
    }
    (ev_dir / "result.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return record


def _spawn_worker(
    *,
    adapter_path: str | Path,
    source_path: str | Path,
    case: int,
    samples: int,
    mode: str,
    seed: int,
    timing_mode: str,
    monitor_name: str,
    device_index: int,
    flush_bytes: int,
    evidence_dir: Path,
    cache_root: Path,
    preflight_only: bool,
    retry_oom_once: bool = True,
) -> dict[str, Any]:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "kernel_agent_rsi.cli",
        "_measure-one",
        "--adapter", str(Path(adapter_path).resolve()),
        "--source", str(Path(source_path).resolve()),
        "--case", str(case),
        "--samples", str(samples),
        "--mode", mode,
        "--seed", str(seed),
        "--timing-mode", timing_mode,
        "--monitor", monitor_name,
        "--device-index", str(device_index),
        "--flush-bytes", str(flush_bytes),
        "--evidence-dir", str(evidence_dir.resolve()),
        "--cache-root", str(cache_root.resolve()),
    ]
    if preflight_only:
        cmd.append("--preflight-only")

    attempts = 2 if retry_oom_once else 1
    proc: subprocess.CompletedProcess[str] | None = None
    for attempt in range(attempts):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            break
        # Retry once on SIGKILL (-9 / 137), typically caused by external cgroup OOM.
        if proc.returncode in (-9, 137) and attempt == 0 and retry_oom_once:
            continue
        break

    assert proc is not None
    (evidence_dir / "process.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(
            f"isolated worker failed (exit {proc.returncode}) for {source_path} case={case}: "
            f"{proc.stderr.strip()[-500:]}"
        )
    return json.loads((evidence_dir / "result.json").read_text(encoding="utf-8"))


def run_paired_benchmark(
    *,
    adapter_path: str | Path,
    control_path: str | Path,
    candidate_path: str | Path,
    cases: list[int],
    output_dir: str | Path,
    procs: int = 4,
    samples: int = 20,
    mode: str = "public",
    seed: int = 20260101,
    timing_mode: str = "cold",
    monitor_name: str = "noop",
    device_index: int = 0,
    flush_bytes: int = DEFAULT_COLD_FLUSH_BYTES,
    allow_identical_cases: set[int] | None = None,
    floor_pct: float = 0.5,
    min_pairs: int = 3,
) -> dict[str, Any]:
    """Run a process-isolated ABBA/BAAB paired benchmark across ``cases``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    evidence_root = out / "evidence"
    cache_root = out / "caches"
    allow = set(allow_identical_cases or ())
    schedule = balanced_order(procs)
    sources = (Path(control_path).resolve(), Path(candidate_path).resolve())

    proc_index = 0
    rows: list[dict[str, Any]] = []

    for case in cases:
        preflight: dict[int, dict[str, Any]] = {}
        for side, src in enumerate(sources):
            proc_index += 1
            ev = evidence_root / f"process-{proc_index:03d}-preflight"
            preflight[side] = _spawn_worker(
                adapter_path=adapter_path,
                source_path=src,
                case=case,
                samples=samples,
                mode=mode,
                seed=seed + case,
                timing_mode=timing_mode,
                monitor_name=monitor_name,
                device_index=device_index,
                flush_bytes=flush_bytes,
                evidence_dir=ev,
                cache_root=cache_root,
                preflight_only=True,
            )

        runs: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
        for side in schedule:
            proc_index += 1
            ev = evidence_root / f"process-{proc_index:03d}-timing"
            rec = _spawn_worker(
                adapter_path=adapter_path,
                source_path=sources[side],
                case=case,
                samples=samples,
                mode=mode,
                seed=seed + case,
                timing_mode=timing_mode,
                monitor_name=monitor_name,
                device_index=device_index,
                flush_bytes=flush_bytes,
                evidence_dir=ev,
                cache_root=cache_root,
                preflight_only=False,
            )
            runs[side].append(rec)

        ctrl_sha = preflight[0]["source_sha256"]
        cand_sha = preflight[1]["source_sha256"]
        ctrl_sig = preflight[0]["native_signature"]
        cand_sig = preflight[1]["native_signature"]
        native_drifted = any(
            r["native_signature"] != preflight[side]["native_signature"]
            for side in (0, 1)
            for r in runs[side]
        )
        pairs_us = [
            [float(c["median_us"]), float(k["median_us"])]
            for c, k in zip(runs[0], runs[1])
            if c["median_us"] is not None and k["median_us"] is not None
        ]
        all_correct = all(r["correct"] for side in (0, 1) for r in [preflight[side], *runs[side]])

        row = {
            "case": case,
            "mode": mode,
            "timing_mode": timing_mode,
            "evidence_schema": "kernel-agent-rsi-paired/v1",
            "control_source_sha256": ctrl_sha,
            "candidate_source_sha256": cand_sha,
            "control_cache_dir": preflight[0]["cache_dir"],
            "candidate_cache_dir": preflight[1]["cache_dir"],
            "control_native_signature": ctrl_sig,
            "candidate_native_signature": cand_sig,
            "native_changed_between_preflight_and_timing": native_drifted,
            "native_preflight_passed": True,
            "unchanged_control_case": case in allow,
            "correct": all_correct,
            "schedule": schedule,
            "pairs_us": pairs_us,
            "control_samples_us": [r["samples_us"] for r in runs[0]],
            "candidate_samples_us": [r["samples_us"] for r in runs[1]],
            "environment_protocols": {
                "control": [r["environment_protocol"] for r in runs[0]],
                "candidate": [r["environment_protocol"] for r in runs[1]],
            },
            "cold_protocols": {
                "control": [r["cold_protocol"] for r in runs[0]],
                "candidate": [r["cold_protocol"] for r in runs[1]],
            },
        }
        rows.append(row)

    verdicts = evaluate_results(
        rows,
        floor_pct=floor_pct,
        min_pairs=min_pairs,
        expected_flush_bytes=flush_bytes if timing_mode == "cold" else None,
        allow_identical_cases=allow,
    )
    paired_path = out / "paired.json"
    verdict_md_path = out / "VERDICT.md"
    paired_path.write_text(
        json.dumps(
            {"rows": rows, "verdicts": [v.to_dict() for v in verdicts]},
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )
    verdict_md = render_verdict_markdown(verdicts)
    verdict_md_path.write_text(verdict_md, encoding="utf-8")
    return {
        "paired_json": str(paired_path),
        "verdict_md": str(verdict_md_path),
        "rows": rows,
        "verdicts": [v.to_dict() for v in verdicts],
    }
