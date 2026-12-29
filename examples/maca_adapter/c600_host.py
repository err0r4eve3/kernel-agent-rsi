"""Shell shared by the C600 prefill adapters: case selection, the site build command and the site benchmark.

The site benchmark owns the timing. This module only tells it what to do through KARSI_* variables.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any, Callable, Collection

_SHARED_DIR = str(Path(__file__).resolve().parent.parent / "_shared")
if _SHARED_DIR not in sys.path:
    sys.path.insert(0, _SHARED_DIR)

from karsi_native_cpp import strip_eval_secrets  # noqa: E402


def parse_case_ids(cases_arg: str, known: Collection[int], smoke: Collection[int]) -> list[int]:
    if not cases_arg.strip():
        return list(smoke)
    ids = [int(tok.strip()) for tok in cases_arg.split(",") if tok.strip()]
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise ValueError(f"unknown case ID(s): {unknown}")
    return ids


def timing_mode(args: argparse.Namespace) -> str:
    return "cold" if (getattr(args, "timing_mode", "") or "cold") == "cold" else "warm"


def resources_path(artifact: Path) -> Path:
    return artifact.with_suffix(artifact.suffix + ".resources.json")


def dlink_asm_path(artifact: Path) -> Path:
    return artifact.with_suffix(artifact.suffix + ".dlink-asm")


def build_candidate(args: argparse.Namespace, build_env: str, echo: bool = False) -> tuple[int, str | None]:
    """Run the site build command named by build_env and return (exit code, build log).

    echo repeats the build diagnostics on stderr. Without a build command the source itself becomes the artifact and the log is None.
    """
    src, out = Path(args.source), Path(args.artifact)
    out.parent.mkdir(parents=True, exist_ok=True)
    build_cmd = os.environ.get(build_env, "").strip()
    if not build_cmd:
        out.write_bytes(src.read_bytes())
        return 0, None
    env = strip_eval_secrets()
    env["KARSI_CAND_SOURCE"] = str(src)
    env["KARSI_CAND_ARTIFACT"] = str(out)
    proc = subprocess.run(build_cmd, shell=True, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr or proc.stdout)
        return proc.returncode, None
    diag = (proc.stderr or proc.stdout).strip()
    if echo and diag:
        sys.stderr.write(diag + "\n")
    log = (proc.stdout + "\n" + proc.stderr).strip()
    if log:
        dlink_asm_path(out).write_text(log + "\n", encoding="utf-8")
    return 0, log


def bench_env(*, accuracy: bool, artifact: Path, seed: str, flush_bytes: int, mode: str, graph_capture: bool) -> dict[str, str]:
    """Environment of the site benchmark: what to load, how to time it, and no credentials."""
    env = strip_eval_secrets()
    env["KARSI_CAND_ARTIFACT"] = str(artifact)
    env["KARSI_BENCH_SEED"] = str(seed)
    if graph_capture:
        env["KARSI_CHECK_GRAPH_CAPTURE"] = "1"
    if not accuracy:
        env["KARSI_TIMING_MODE"] = mode
        env["KARSI_PRELOAD_MS"] = "200"
        env["KARSI_CLEAN_L2_FLUSH"] = "1"
    if mode == "warm":
        env["KARSI_FLUSH_BYTES"] = "0"  # also overrides an inherited request
    elif flush_bytes > 0:
        env["KARSI_FLUSH_BYTES"] = str(flush_bytes)
    return env


def run_bench(cmd: list[str], env: dict[str, str]) -> int:
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr or proc.stdout)
    return proc.returncode


def bench_single(args: argparse.Namespace, bench_multi: Callable[[argparse.Namespace], int]) -> int:
    """Run bench_multi for args.case and print that case's entry alone."""
    cid = str(int(args.case))
    buf = StringIO()
    with redirect_stdout(buf):
        rc = bench_multi(argparse.Namespace(**{**vars(args), "cases": cid}))
    if rc != 0:
        return rc
    entry: dict[str, Any] = json.loads(buf.getvalue())["cases"][cid]
    print(json.dumps(entry))
    return 0
