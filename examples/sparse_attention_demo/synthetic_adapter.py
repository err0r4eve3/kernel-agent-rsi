"""Synthetic adapter for demonstrating process-isolated paired benchmarks."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any


def make_inputs(case: int, mode: str = "public", seed: int = 20260101) -> dict[str, Any]:
    return {"case": case, "mode": mode, "seed": seed}


def compile_identity(source_path: str, case: int) -> str:
    content = Path(source_path).read_bytes()
    return hashlib.sha256(content + f":case={case}".encode()).hexdigest()


def check_correct(source_path: str, case: int, inputs: dict[str, Any]) -> bool:
    meta = json.loads(Path(source_path).read_text(encoding="utf-8"))
    return bool(meta.get("correct", True))


def flush_l2(flush_bytes: int) -> None:
    # CPU demo stub; a real GPU adapter writes flush_bytes to a scratch tensor and syncs.
    _ = flush_bytes


def time_once_us(source_path: str, case: int, inputs: dict[str, Any]) -> float:
    meta = json.loads(Path(source_path).read_text(encoding="utf-8"))
    base = float(meta["latency_us"])
    jitter = float(meta.get("jitter_pct", 0.3))
    rng = random.Random()
    factor = 1.0 + rng.uniform(-jitter, jitter) / 100.0
    return base * factor
