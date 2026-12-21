#!/usr/bin/env python3
"""Thin stdlib bridge exposing existing Python GPU adapters via JSON stdout.

Used by the Go control plane (`internal/adapter`) without CGO or heavy deps.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernel_agent_rsi.gpu_monitor import (  # noqa: E402
    get_monitor,
    make_environment_protocol,
    record_environment_reading,
)
from kernel_agent_rsi.verdict import COLD_SCHEMA  # noqa: E402


def _load_module(path: str | Path) -> Any:
    spec = importlib.util.spec_from_file_location("karsi_bridge_adapter", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load adapter module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Thin JSON bridge for kernel-agent-rsi Python adapters.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("preflight", "measure"):
        sp = sub.add_parser(name)
        sp.add_argument("--adapter", required=True)
        sp.add_argument("--source", required=True)
        sp.add_argument("--case", type=int, required=True)
        sp.add_argument("--mode", default="public")
        sp.add_argument("--seed", type=int, default=20260101)
        sp.add_argument("--cache-dir", default="")
        if name == "measure":
            sp.add_argument("--samples", type=int, default=10)
            sp.add_argument("--timing-mode", choices=("cold", "warm"), default="cold")
            sp.add_argument("--flush-bytes", type=int, default=256 << 20)
            sp.add_argument("--monitor", default="noop")
            sp.add_argument("--device-index", type=int, default=0)

    args = parser.parse_args()
    source_path = str(Path(args.source).resolve())
    source_sha = _sha256_file(source_path)
    if args.cache_dir:
        Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
        os.environ["KERNEL_OPT_CACHE_DIR"] = str(Path(args.cache_dir).resolve())

    adapter = _load_module(args.adapter)
    inputs = adapter.make_inputs(args.case, mode=args.mode, seed=args.seed)
    native_sig = (
        str(adapter.compile_identity(source_path, args.case))
        if hasattr(adapter, "compile_identity")
        else None
    )
    ok = bool(adapter.check_correct(source_path, args.case, inputs))

    if args.cmd == "preflight":
        print(json.dumps({
            "source_sha256": source_sha,
            "native_signature": native_sig,
            "correct": ok,
            "cache_dir": args.cache_dir,
        }))
        return 0

    env_proto = make_environment_protocol(args.monitor)
    monitor = get_monitor(args.monitor, device_index=args.device_index)
    record_environment_reading(env_proto, monitor, "before_percent")
    if args.timing_mode == "cold" and not hasattr(adapter, "flush_l2"):
        raise RuntimeError("timing_mode='cold' requires adapter.flush_l2(flush_bytes)")

    samples_us: list[float] = []
    flushes = 0
    for _ in range(args.samples):
        if args.timing_mode == "cold":
            adapter.flush_l2(args.flush_bytes)
            flushes += 1
        samples_us.append(float(adapter.time_once_us(source_path, args.case, inputs)))
    record_environment_reading(env_proto, monitor, "after_percent")

    cold_proto = None
    if args.timing_mode == "cold":
        cold_proto = {
            "schema": COLD_SCHEMA,
            "flush_bytes": args.flush_bytes,
            "samples": len(samples_us),
            "pre_call_flushes": flushes,
            "aggregation": "median",
        }

    print(json.dumps({
        "source_sha256": source_sha,
        "native_signature": native_sig,
        "correct": ok,
        "samples_us": samples_us,
        "median_us": statistics.median(samples_us) if samples_us else None,
        "cold_protocol": cold_proto,
        "environment_protocol": env_proto,
        "cache_dir": str(Path(args.cache_dir).resolve()) if args.cache_dir else "",
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
