#!/usr/bin/env python3
"""Pure-stdlib tiered adapter bridge for C600 Soft-FP8 prefill_dense campaigns.

Absorbs the useful operational guards from the C600 V5 single-session controller while
keeping kernel-agent-rsi's tiered quick(3 smoke) -> full(21 ABBA) early-stop funnel and
allowing multi-file/dispatch evolution instead of locking edits to a single .cu file.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import mmap
import os
import re
import secrets
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

# 21 prefill_dense cases indexed 1..21; cases 4 (qb-T768 -> byteperm), 2 (oproj-T1536 -> bring2),
# and 7 (qkv-T768 -> qkv_native) cover all three Soft-FP8 dispatch routes for fast quick screening.
CASES: list[dict[str, Any]] = [
    {"id": 1, "name": "oproj-T768", "O": 6144, "T": 768, "K": 16384, "route": "byteperm"},
    {"id": 2, "name": "oproj-T1536", "O": 6144, "T": 1536, "K": 16384, "route": "bring2"},
    {"id": 3, "name": "oproj-T2048", "O": 6144, "T": 2048, "K": 16384, "route": "byteperm"},
    {"id": 4, "name": "qb-T768", "O": 16384, "T": 768, "K": 2048, "route": "byteperm"},
    {"id": 5, "name": "qb-T1536", "O": 16384, "T": 1536, "K": 2048, "route": "byteperm"},
    {"id": 6, "name": "qb-T2048", "O": 16384, "T": 2048, "K": 2048, "route": "byteperm"},
    {"id": 7, "name": "qkv-T768", "O": 2624, "T": 768, "K": 6144, "route": "qkv_native"},
    {"id": 8, "name": "qkv-T1536", "O": 2624, "T": 1536, "K": 6144, "route": "qkv_native"},
    {"id": 9, "name": "qkv-T2048", "O": 2624, "T": 2048, "K": 6144, "route": "qkv_native"},
    {"id": 10, "name": "sharedup-T3072", "O": 1024, "T": 3072, "K": 6144, "route": "byteperm"},
    {"id": 11, "name": "sharedup-T6144", "O": 1024, "T": 6144, "K": 6144, "route": "byteperm"},
    {"id": 12, "name": "sharedup-T8192", "O": 1024, "T": 8192, "K": 6144, "route": "byteperm"},
    {"id": 13, "name": "shareddown-T3072", "O": 6144, "T": 3072, "K": 512, "route": "byteperm"},
    {"id": 14, "name": "shareddown-T6144", "O": 6144, "T": 6144, "K": 512, "route": "byteperm"},
    {"id": 15, "name": "shareddown-T8192", "O": 6144, "T": 8192, "K": 512, "route": "byteperm"},
    {"id": 16, "name": "earlyup-T768", "O": 24576, "T": 768, "K": 6144, "route": "byteperm"},
    {"id": 17, "name": "earlyup-T1536", "O": 24576, "T": 1536, "K": 6144, "route": "byteperm"},
    {"id": 18, "name": "earlyup-T2048", "O": 24576, "T": 2048, "K": 6144, "route": "byteperm"},
    {"id": 19, "name": "earlydown-T768", "O": 6144, "T": 768, "K": 12288, "route": "byteperm"},
    {"id": 20, "name": "earlydown-T1536", "O": 6144, "T": 1536, "K": 12288, "route": "byteperm"},
    {"id": 21, "name": "earlydown-T2048", "O": 6144, "T": 2048, "K": 12288, "route": "byteperm"},
]

SMOKE_CASE_IDS = (4, 2, 7)  # qb-T768 (byteperm), oproj-T1536 (bring2), qkv-T768 (qkv_native)
_CASE_BY_ID = {c["id"]: c for c in CASES}


def parse_case_ids(cases_arg: str) -> list[int]:
    if not cases_arg.strip():
        return list(SMOKE_CASE_IDS)
    ids = [int(tok.strip()) for tok in cases_arg.split(",") if tok.strip()]
    unknown = [i for i in ids if i not in _CASE_BY_ID]
    if unknown:
        raise ValueError(f"unknown case ID(s): {unknown}")
    return ids


def verify_safetensors_slices(weights_path: Path, slice_specs: list[dict[str, Any]]) -> int:
    """Verify TP4-rank-0 logical slices in a safetensors checkpoint via mmap on CPU."""
    with weights_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        header_len = struct.unpack_from("<Q", data, 0)[0]
        header_end = 8 + header_len
        header = json.loads(data[8:header_end].decode("utf-8"))
        for item in slice_specs:
            key = item["key"]
            if key not in header:
                raise ValueError(f"missing checkpoint tensor {key}")
            tensor = header[key]
            width = 1 if tensor["dtype"] == "F8_E4M3" else 4
            rows, cols = tensor["shape"]
            start, end = tensor["data_offsets"]
            if end - start != rows * cols * width or not (0 <= start <= end <= len(data) - header_end):
                raise ValueError(f"corrupt tensor offsets/shape for {key}")
            r0, c0 = item["offsets"]
            nr, nc = item["shape"]
            digest = hashlib.sha256()
            view = memoryview(data)
            try:
                for row in range(r0, r0 + nr):
                    pos = header_end + start + (row * cols + c0) * width
                    digest.update(view[pos : pos + nc * width])
            finally:
                view.release()
            if digest.hexdigest() != item["sha256"]:
                raise ValueError(f"slice SHA-256 mismatch for {key}")
    return len(slice_specs)


def _bf16_u16_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def check_root_anchor_bf16_drift(
    root_u16: list[int],
    cand_u16: list[int],
    max_relative_l2: float = 0.003,
    min_cosine: float = 0.9999,
) -> dict[str, Any]:
    """Compare sampled BF16 uint16 outputs against the pinned root baseline to block multi-hop drift."""
    if len(root_u16) != len(cand_u16) or not root_u16:
        raise ValueError("sampled BF16 anchor length mismatch")
    a = [_bf16_u16_to_f32(v) for v in root_u16]
    b = [_bf16_u16_to_f32(v) for v in cand_u16]
    if not all(math.isfinite(x) for x in a) or not all(math.isfinite(x) for x in b):
        return {"relative_l2": 1.0, "cosine": 0.0, "passed": False, "reason": "non_finite"}
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        equal = a == b
        rel, cos = (0.0, 1.0) if equal else (1.0, 0.0)
    else:
        diff_sq = sum((y - x) * (y - x) for x, y in zip(a, b))
        dot = sum(x * y for x, y in zip(a, b))
        rel = math.sqrt(diff_sq) / norm_a
        cos = dot / (norm_a * norm_b)
    return {
        "relative_l2": rel,
        "cosine": cos,
        "passed": rel <= max_relative_l2 and cos >= min_cosine,
    }


def extract_maca_resource_summary(log_text: str) -> dict[str, Any]:
    """Extract MTregisters, spill bytes, and shared/WSM bytes from mxcc or cu-bridge logs."""
    regs = [
        int(m.group(1) or m.group(2))
        for m in re.finditer(
            r"(?i)(?:\bused\s+(\d+)\s+mtregisters?\b|\b(?:mt(?:reg(?:isters?)?)?|registers?)\s*[:=]?\s*(\d+)\b)",
            log_text,
        )
    ]
    spills = [
        int(m.group(1))
        for m in re.finditer(r"(?i)(\d+)\s+bytes?\s+spill\s+(?:stores?|loads?)", log_text)
    ]
    smem = [
        int(m.group(1) or m.group(2))
        for m in re.finditer(
            r"(?i)(?:(\d+)\s+bytes?\s+shared\s+mem(?:ory)?\b|\b(?:group_segment_fixed_size|wsm|shared(?:\s+mem(?:ory)?)?)\s*[:=]?\s*(\d+)\b)",
            log_text,
        )
    ]
    return {
        "n_regs": max(regs) if regs else 0,
        "n_spills": sum(spills),
        "shared_bytes": max(smem) if smem else 0,
    }


def strip_eval_secrets(env: dict[str, str]) -> dict[str, str]:
    """Remove LLM API credentials before launching untrusted GPU compilation or benchmarks."""
    secret_re = re.compile(r"(?i)(?:_KEY|_TOKEN|_SECRET|_PASSWORD|APIKEY)$")
    return {k: v for k, v in env.items() if not secret_re.search(k)}


def probe_session_resume(
    runner: Callable[[list[str], dict[str, str]], dict[str, Any]],
    marker: str | None = None,
) -> dict[str, Any]:
    """Two-turn probe verifying real file editing and thread_id persistence across Responses resume."""
    token = marker or ("EP-" + secrets.token_hex(5))
    with tempfile.TemporaryDirectory(prefix="karsi-c600-probe-") as td:
        work = Path(td)
        probe_file = work / "probe.txt"
        probe_file.write_text("PENDING\n", encoding="utf-8")
        turn1 = runner(
            ["turn1", str(probe_file), f"Replace PENDING with C600_OK and remember marker {token}."],
            {"work": str(work), "marker": token},
        )
        t1_id = str(turn1.get("thread_id") or "")
        if not t1_id:
            return {"passed": False, "reason": "turn1 missing thread_id"}
        if probe_file.read_text(encoding="utf-8") != "C600_OK\n":
            return {"passed": False, "reason": "turn1 did not update probe.txt to C600_OK"}
        turn2 = runner(
            ["resume", t1_id, "Return finish_episode summary containing the marker from turn1."],
            {"work": str(work), "thread_id": t1_id, "marker": token},
        )
        t2_id = str(turn2.get("thread_id") or "")
        summary = str(turn2.get("summary") or "")
        if t2_id != t1_id:
            return {"passed": False, "reason": f"thread_id drifted: {t1_id} -> {t2_id}"}
        if token.lower() not in summary.lower():
            return {"passed": False, "reason": "resume turn lost session marker"}
        return {"passed": True, "thread_id": t1_id, "marker": token}


def cmd_inspect(args: argparse.Namespace) -> int:
    ids = parse_case_ids(args.cases)
    cases = []
    for cid in ids:
        c = _CASE_BY_ID[cid]
        cases.append(
            {
                "case": cid,
                "name": c["name"],
                "route": c["route"],
                "tensors": [
                    {"name": "weight", "shape": [c["O"], c["K"]], "dtype": "float8_e4m3fn", "numel": c["O"] * c["K"]},
                    {"name": "x", "shape": [c["T"], c["K"]], "dtype": "bfloat16", "numel": c["T"] * c["K"]},
                ],
            }
        )
    print(json.dumps({"available": True, "smoke_cases": list(SMOKE_CASE_IDS), "cases": cases}))
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    src = Path(args.source)
    out = Path(args.artifact)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Delegate to site-specific build command if configured via C600_BUILD_CMD; otherwise copy source manifest.
    build_cmd = os.environ.get("C600_BUILD_CMD", "").strip()
    if not build_cmd:
        out.write_bytes(src.read_bytes())
        return 0
    env = strip_eval_secrets(dict(os.environ))
    env["KARSI_CAND_SOURCE"] = str(src)
    env["KARSI_CAND_ARTIFACT"] = str(out)
    proc = subprocess.run(build_cmd, shell=True, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr or proc.stdout)
        return proc.returncode
    summary = extract_maca_resource_summary(proc.stdout + "\n" + proc.stderr)
    out.with_suffix(out.suffix + ".resources.json").write_text(json.dumps(summary), encoding="utf-8")
    combined_diag = (proc.stdout + "\n" + proc.stderr).strip()
    if combined_diag:
        out.with_suffix(out.suffix + ".dlink-asm").write_text(combined_diag + "\n", encoding="utf-8")
    diag_out = (proc.stderr or proc.stdout).strip()
    if diag_out:
        sys.stderr.write(diag_out + "\n")
    return 0


def _run_bench_cli(case_ids: list[int], report_path: Path, *, accuracy: bool, artifact: Path, seed: str, flush_bytes: int = 0, samples: int = 0, check_graph_capture: bool = False, timing_mode: str = "cold") -> int:
    case_names = [_CASE_BY_ID[cid]["name"] for cid in case_ids]
    env = strip_eval_secrets(dict(os.environ))
    env["KARSI_CAND_ARTIFACT"] = str(artifact)
    if not accuracy:
        env["KARSI_TIMING_MODE"] = timing_mode
        env["KARSI_PRELOAD_MS"] = "200"
        env["KARSI_CLEAN_L2_FLUSH"] = "1"
    if timing_mode == "warm":
        env["KARSI_FLUSH_BYTES"] = "0"  # also overrides an inherited request
    elif flush_bytes > 0:
        env["KARSI_FLUSH_BYTES"] = str(flush_bytes)
    if samples > 0:
        env["KARSI_BENCH_SAMPLES"] = str(samples)
    if check_graph_capture:
        env["KARSI_CHECK_GRAPH_CAPTURE"] = "1"
    bench_cmd = env.get("C600_BENCH_CMD", "").strip()
    if bench_cmd:
        cmd = bench_cmd.split()
    else:
        bench_dir = env.get("C600_BENCH_DIR", "").strip()
        if not bench_dir:
            sys.stderr.write("missing C600_BENCH_CMD or C600_BENCH_DIR for host evaluation\n")
            return 2
        cmd = [sys.executable, "-B", "-u", str(Path(bench_dir) / "benchmark.py")]
    cmd.extend(["--cases", *case_names, "--output", str(report_path)])
    if accuracy:
        cmd.append("--accuracy")
    else:
        cmd.append("--no-graph")
    env["KARSI_BENCH_SEED"] = str(seed)
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr or proc.stdout)
    return proc.returncode


def _read_u16_bf16_file(path: Path) -> list[int]:
    raw = path.read_bytes()
    if len(raw) % 2 != 0:
        raise ValueError(f"odd byte length in BF16 anchor file {path}")
    return list(struct.unpack(f"<{len(raw) // 2}H", raw))


def cmd_check_multi(args: argparse.Namespace) -> int:
    ids = parse_case_ids(args.cases)
    artifact = Path(args.artifact)
    want_gc = bool(getattr(args, "check_graph_capture", False))
    with tempfile.TemporaryDirectory(prefix="karsi-c600-chk-") as td:
        report_path = Path(td) / "accuracy.json"
        rc = _run_bench_cli(ids, report_path, accuracy=True, artifact=artifact, seed=args.seed, check_graph_capture=want_gc)
        if rc != 0:
            return rc
        doc = json.loads(report_path.read_text(encoding="utf-8"))
        rows_by_name = {r["case"]: r for r in doc.get("rows", [])}
        failures: list[str] = []
        gc_failed = False
        root_samples_dir = os.environ.get("C600_ROOT_SAMPLES_DIR", "").strip()
        cand_samples_dir = os.environ.get("DENSE_SAMPLE_DIR", "").strip()
        if not cand_samples_dir:
            isolated_samples = artifact.parent / f"samples_s{args.seed}"
            if isolated_samples.is_dir():
                cand_samples_dir = str(isolated_samples)
        for cid in ids:
            cname = _CASE_BY_ID[cid]["name"]
            row = rows_by_name.get(cname)
            if not row:
                failures.append(f"case{cid} ({cname}): missing accuracy row")
                continue
            if not row.get("passed"):
                failures.append(f"case{cid} ({cname}): numerical accuracy gate failed")
                continue
            graph = (row.get("graph") or {}).get("soft_fp8")
            if not isinstance(graph, dict) or graph.get("replays") != 8 or graph.get("bitwise_equal") is not True:
                failures.append(f"case{cid} ({cname}): Graph8 replay check failed ({graph})")
                gc_failed = True
                continue
            if want_gc:
                if graph.get("sync_violation") is True or graph.get("zero_host_sync") is False:
                    failures.append(f"case{cid} ({cname}): graph_capture host sync violation ({graph})")
                    gc_failed = True
                    continue
                if graph.get("mutated_replay_verified") is False:
                    failures.append(f"case{cid} ({cname}): graph_capture mutated-input copy_ replay failed ({graph})")
                    gc_failed = True
                    continue
            if root_samples_dir and cand_samples_dir:
                rp = Path(root_samples_dir) / f"{cname}.bf16"
                cp = Path(cand_samples_dir) / f"{cname}.bf16"
                if rp.is_file() and cp.is_file():
                    drift = check_root_anchor_bf16_drift(_read_u16_bf16_file(rp), _read_u16_bf16_file(cp))
                    if not drift["passed"]:
                        failures.append(
                            f"case{cid} ({cname}): root-anchor BF16 drift exceeded (rel_l2={drift['relative_l2']:.5f}, cos={drift['cosine']:.6f})"
                        )
        if doc.get("passed") is not True or failures:
            tag = "graph_capture: " if gc_failed else ""
            sys.stderr.write("check-multi failed: " + tag + " | ".join(failures or [f"case{ids[0]}: overall passed != true"]) + "\n")
            return 1
    return 0


def _timing_mode(args: argparse.Namespace) -> str:
    return "cold" if (getattr(args, "timing_mode", "") or "cold") == "cold" else "warm"


def cmd_bench_multi(args: argparse.Namespace) -> int:
    ids = parse_case_ids(args.cases)
    artifact = Path(args.artifact)
    res_path = artifact.with_suffix(artifact.suffix + ".resources.json")
    res_info: dict[str, Any] = {}
    if res_path.is_file():
        res_info = json.loads(res_path.read_text(encoding="utf-8"))
    want_samples = int(getattr(args, "samples", 12) or 12)
    with tempfile.TemporaryDirectory(prefix="karsi-c600-bnc-") as td:
        report_path = Path(td) / "perf.json"
        rc = _run_bench_cli(ids, report_path, accuracy=False, artifact=artifact, seed=args.seed, flush_bytes=int(getattr(args, "flush_bytes", 0) or 0), samples=want_samples, timing_mode=_timing_mode(args))
        if rc != 0:
            return rc
        doc = json.loads(report_path.read_text(encoding="utf-8"))
        rows_by_name = {r["case"]: r for r in doc.get("rows", [])}
        out_cases: dict[str, dict[str, Any]] = {}
        for cid in ids:
            cname = _CASE_BY_ID[cid]["name"]
            row = rows_by_name.get(cname)
            if not row:
                sys.stderr.write(f"bench-multi missing case{cid} ({cname})\n")
                return 1
            soft = (row.get("kernel_sum") or {}).get("soft_fp8") or {}
            calls = soft.get("calls") or []
            if not calls or any(len(c.get("kernels") or []) != 1 for c in calls):
                sys.stderr.write(f"bench-multi case{cid} ({cname}): expected calls with exactly 1 fused kernel each\n")
                return 1
            if want_samples == 12 and len(calls) != 12:
                sys.stderr.write(f"bench-multi case{cid} ({cname}): expected 12 calls with exactly 1 fused kernel each\n")
                return 1
            if want_samples > 0 and len(calls) < want_samples:
                sys.stderr.write(f"bench-multi case{cid} ({cname}): expected >= {want_samples} calls, got {len(calls)}\n")
                return 1
            raw_call_count = len(calls)
            sliced_calls = calls[:want_samples] if 0 < want_samples < raw_call_count else calls
            durations_us = [float(c["kernels"][0]["duration_us"]) for c in sliced_calls]
            if not all(math.isfinite(v) and v > 0 for v in durations_us):
                sys.stderr.write(f"bench-multi case{cid} ({cname}): invalid kernel duration_us\n")
                return 1
            ordered = sorted(durations_us)
            mid = len(ordered) // 2
            median_us = ordered[mid] if len(ordered) % 2 == 1 else 0.5 * (ordered[mid - 1] + ordered[mid])
            entry: dict[str, Any] = {
                "samples_us": durations_us,
                "gpu_event_us": median_us,
            }
            raw_wall = soft.get("wall_us", row.get("wall_us", row.get("e2e_us")))
            if raw_wall is None:
                call_walls = [float(c["wall_us"]) for c in sliced_calls if c.get("wall_us") is not None and math.isfinite(float(c["wall_us"])) and float(c["wall_us"]) > 0]
                if call_walls:
                    cw = sorted(call_walls)
                    cm = len(cw) // 2
                    raw_wall = cw[cm] if len(cw) % 2 == 1 else 0.5 * (cw[cm - 1] + cw[cm])
            if raw_wall is not None and math.isfinite(float(raw_wall)) and float(raw_wall) > 0:
                entry["wall_us"] = float(raw_wall)
            if any("pre_call_flushed" in c or "flushed" in c for c in sliced_calls):
                entry["pre_call_flushes"] = sum(1 for c in sliced_calls if bool(c.get("pre_call_flushed", c.get("flushed", False))))
            elif "pre_call_flushes" in soft or "pre_call_flushes" in row:
                raw_flushes = int(soft["pre_call_flushes"]) if "pre_call_flushes" in soft else int(row["pre_call_flushes"])
                if len(sliced_calls) < raw_call_count and raw_flushes == raw_call_count:
                    entry["pre_call_flushes"] = len(durations_us)
                else:
                    entry["pre_call_flushes"] = raw_flushes
            if _timing_mode(args) == "warm" and entry.get("pre_call_flushes", 0) > 0:
                sys.stderr.write(f"bench-multi case{cid} ({cname}): host benchmark flushed in warm timing mode\n")
                return 1
            for k in ("n_regs", "n_spills", "shared_bytes"):
                if k in res_info:
                    entry[k] = res_info[k]
            out_cases[str(cid)] = entry
        print(json.dumps({"cases": out_cases}))
    return 0


def cmd_bench_single(args: argparse.Namespace) -> int:
    cid = int(args.case)
    buf = io.StringIO()
    from contextlib import redirect_stdout

    with redirect_stdout(buf):
        rc = cmd_bench_multi(argparse.Namespace(artifact=args.artifact, cases=str(cid), seed=args.seed, samples=args.samples, flush_bytes=int(getattr(args, "flush_bytes", 0) or 0), timing_mode=_timing_mode(args)))
    if rc != 0:
        return rc
    entry = json.loads(buf.getvalue())["cases"][str(cid)]
    print(json.dumps(entry))
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    cid = int(args.case)
    if cid not in _CASE_BY_ID:
        sys.stderr.write(f"unknown case {cid}\n")
        return 2
    spec = _CASE_BY_ID[cid]
    with tempfile.TemporaryDirectory(prefix="karsi-c600-prof-") as td:
        td_path = Path(td)
        cache_dir = Path(args.cache_dir) if getattr(args, "cache_dir", "") else td_path
        cache_dir.mkdir(parents=True, exist_ok=True)
        if getattr(args, "artifact", ""):
            artifact = Path(args.artifact)
        elif getattr(args, "cache_dir", ""):
            sha12 = hashlib.sha256(Path(args.source).read_bytes()).hexdigest()[:12]
            artifact = cache_dir / f"cand_{sha12}.so"
            if not artifact.is_file() or artifact.stat().st_size == 0:
                rc_c = cmd_compile(argparse.Namespace(source=args.source, artifact=str(artifact)))
                if rc_c != 0:
                    return rc_c
        else:
            artifact = td_path / "cand_profile.so"
            rc_c = cmd_compile(argparse.Namespace(source=args.source, artifact=str(artifact)))
            if rc_c != 0:
                return rc_c
        asm_src = artifact.with_suffix(artifact.suffix + ".dlink-asm")
        if asm_src.is_file() and getattr(args, "cache_dir", ""):
            dst_asm = cache_dir / "candidate.dlink-asm"
            dst_asm.write_text(asm_src.read_text(encoding="utf-8"), encoding="utf-8")
        res_info: dict[str, Any] = {}
        res_path = artifact.with_suffix(artifact.suffix + ".resources.json")
        if res_path.is_file():
            res_info = json.loads(res_path.read_text(encoding="utf-8"))

        report_path = td_path / "profile_perf.json"
        rc = _run_bench_cli([cid], report_path, accuracy=False, artifact=artifact, seed=args.seed)
        if rc != 0:
            return rc
        doc = json.loads(report_path.read_text(encoding="utf-8"))
        rows_by_name = {r["case"]: r for r in doc.get("rows", [])}
        row = rows_by_name.get(spec["name"]) or {}
        calls = ((row.get("kernel_sum") or {}).get("soft_fp8") or {}).get("calls") or []
        per_call_totals: list[float] = []
        subkernel_totals: dict[str, float] = {}
        subkernel_counts: dict[str, int] = {}
        for call in calls:
            ks = call.get("kernels") or []
            csum = 0.0
            for idx, k in enumerate(ks):
                dur = float(k.get("duration_us", 0.0) or 0.0)
                if dur <= 0:
                    continue
                csum += dur
                kname = str(k.get("name") or f"subkernel_{idx}")
                subkernel_totals[kname] = subkernel_totals.get(kname, 0.0) + dur
                subkernel_counts[kname] = subkernel_counts.get(kname, 0) + 1
            if csum > 0:
                per_call_totals.append(csum)
        per_call_totals.sort()
        med_us = per_call_totals[len(per_call_totals) // 2] if per_call_totals else 0.0
        # Minimum semantic traffic: FP8 weight (O*K*1B) + BF16 activation (T*K*2B) + BF16 output (T*O*2B).
        traffic_bytes = spec["O"] * spec["K"] + 2 * spec["T"] * spec["K"] + 2 * spec["T"] * spec["O"]
        flops = 2.0 * spec["T"] * spec["O"] * spec["K"]
        gbps = (traffic_bytes / (med_us * 1e-6) / 1e9) if med_us > 0 else 0.0
        tflops = (flops / (med_us * 1e-6) / 1e12) if med_us > 0 else 0.0
        parts = [
            f"case {cid} ({spec['name']} T={spec['T']} O={spec['O']} K={spec['K']}): "
            f"gpu_event_us={med_us:.1f}us, ~{traffic_bytes/1e6:.2f}MB traffic, {gbps:.0f} GB/s, {tflops:.2f} TFLOPS"
        ]
        tot_sub = sum(subkernel_totals.values())
        if tot_sub > 0:
            ranked = sorted(subkernel_totals.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
            ncalls = max(1, len(calls))
            h_items = [
                f"{kn}={100.0*ku/tot_sub:.1f}% ({ku/ncalls:.1f}us/call)"
                for kn, ku in ranked
            ]
            parts.append("hotspots: " + ", ".join(h_items))
        if res_info:
            parts.append(
                f"maca_resources: n_regs={res_info.get('n_regs', '-')} "
                f"n_spills={res_info.get('n_spills', 0)} shared_bytes={res_info.get('shared_bytes', 0)}"
            )
        print("; ".join(parts))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="C600 prefill_dense tiered adapter bridge")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect")
    p_ins.add_argument("--cases", default="")

    p_cmp = sub.add_parser("compile")
    p_cmp.add_argument("--source", required=True)
    p_cmp.add_argument("--artifact", required=True)

    p_chk = sub.add_parser("check-multi")
    p_chk.add_argument("--artifact", required=True)
    p_chk.add_argument("--cases", default="")
    p_chk.add_argument("--seed", default="0")
    p_chk.add_argument("--check-graph-capture", action="store_true")

    p_bnc_s = sub.add_parser("bench-single")
    p_bnc_s.add_argument("--artifact", required=True)
    p_bnc_s.add_argument("--case", required=True)
    p_bnc_s.add_argument("--seed", default="0")
    p_bnc_s.add_argument("--samples", type=int, default=12)
    p_bnc_s.add_argument("--flush-bytes", type=int, default=0)
    p_bnc_s.add_argument("--timing-mode", default="cold")

    p_bnc = sub.add_parser("bench-multi")
    p_bnc.add_argument("--artifact", required=True)
    p_bnc.add_argument("--cases", default="")
    p_bnc.add_argument("--seed", default="0")
    p_bnc.add_argument("--samples", type=int, default=12)
    p_bnc.add_argument("--flush-bytes", type=int, default=0)
    p_bnc.add_argument("--timing-mode", default="cold")

    p_prf = sub.add_parser("profile")
    p_prf.add_argument("--source", default="")
    p_prf.add_argument("--artifact", default="")
    p_prf.add_argument("--case", required=True)
    p_prf.add_argument("--seed", default="0")
    p_prf.add_argument("--cache-dir", default="")

    args = ap.parse_args(argv)
    if args.cmd == "inspect":
        return cmd_inspect(args)
    if args.cmd == "compile":
        return cmd_compile(args)
    if args.cmd == "check-multi":
        return cmd_check_multi(args)
    if args.cmd == "bench-single":
        return cmd_bench_single(args)
    if args.cmd == "bench-multi":
        return cmd_bench_multi(args)
    if args.cmd == "profile":
        return cmd_profile(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
