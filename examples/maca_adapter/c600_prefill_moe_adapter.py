#!/usr/bin/env python3
"""Pure-stdlib tiered adapter bridge for C600 Soft-FP8 prefill_moe campaigns.

Absorbs the operational guards learned from metax-moe-agent and C600 Prefill-MoE V5:
- zero-cost local dispatch legality gate before spending GPU rounds
- role-scoped rebuild planning (`csrc/common/` invalidates all roles; role dirs rebuild only themselves)
- isolated native `.so` staging with updated `SOURCES.json` bytes + sha256 pins
- multi-line `cu-bridge -resource-usage` / `mxcc -Rpass-analysis` parser with `two_cta_eligible` tag
- poisoned CUDA Graph replay bitwise QA gate across requested batches
- tiered smoke(4) -> full(10) screening while keeping multi-role `.so` and dispatch evolution open
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_SHARED_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_shared"))
if _SHARED_DIR not in sys.path:
    sys.path.insert(0, _SHARED_DIR)

from karsi_py_eval import (  # noqa: E402
    build_zipfian_topk_ids,
    check_graph_capture,
    summarize_routing_skew,
)

EXPERTS = 256
HIDDEN_SIZE = 6144
H7168_HIDDEN_SIZE = 7168
INTERMEDIATE_TP4 = 512
TOPK = 8
DEFAULT_ZIPF_ALPHA = 1.25
MIN_ZIPF_ALPHA = 1.1
MAX_ZIPF_ALPHA = 1.5
VALID_ROUTING_PROFILES = ("uniform", "zipf")
FIXED_MICRO_BATCH = 128
LEGAL_KM = (16, 32, 64, 128, 256)
KNOWN_PATHS = (
    "small-auto",
    "generic-G1+range-G2",
    "range-G1+range-G2",
    "packed-G1+packed-G2",
    "V3-G1+ZeroCopy-R9",
    "V3-G1+packed-G2",
    "V3-G1m64+ResA-G2",
    "V3-G1m128+ResA-G2",
)
SMALL_BAND_ALLOWED_PATHS = (
    "small-auto",
    "V3-G1+ZeroCopy-R9",
    "V3-G1m64+ResA-G2",
    "V3-G1m128+ResA-G2",
)
DEFAULT_ROLES = (
    "primary",
    "small_auto",
    "g1_generic",
    "g1_pairinfo_range",
    "author_g1",
    "packed_bridge",
    "g2_generic",
    "g2_packed",
)

BATCHES: tuple[int, ...] = (512, 1024, 1536, 2048, 3072, 4096, 5120, 6144, 7168, 8192)
CASES: list[dict[str, Any]] = [
    {"id": idx + 1, "batch": b, "name": f"moe-B{b}", "route": (
        "small-auto" if b < 2048 else "packed" if b == 8192 else "generic" if b < 4096 else "range"
    )}
    for idx, b in enumerate(BATCHES)
]
# B=512 (small-auto), B=1536 (small/v3 crossover), B=2048 (generic/range), B=8192 (packed).
SMOKE_CASE_IDS = (1, 3, 4, 10)
_CASE_BY_ID = {c["id"]: c for c in CASES}
_SECRET_RE = re.compile(r"(?i)(?:_KEY|_TOKEN|_SECRET|_PASSWORD|APIKEY)$")


def strip_eval_secrets(env: dict[str, str]) -> dict[str, str]:
    """Remove LLM API credentials before launching untrusted GPU compilation or benchmarks."""
    return {k: v for k, v in env.items() if not _SECRET_RE.search(k)}


def parse_case_ids(cases_arg: str) -> list[int]:
    if not cases_arg.strip():
        return list(SMOKE_CASE_IDS)
    ids = [int(tok.strip()) for tok in cases_arg.split(",") if tok.strip()]
    unknown = [i for i in ids if i not in _CASE_BY_ID]
    if unknown:
        raise ValueError(f"unknown case ID(s): {unknown}")
    return ids


def check_dispatch_legality(
    path: str | None,
    km: int | None,
    batch: int | None,
    *,
    diagnostic: bool = False,
) -> str | None:
    """Return None when (path, km, batch) is legal under shipped MoE kernel constraints, else a reason."""
    if path is not None and path not in KNOWN_PATHS:
        return f"unknown path {path!r}; expected one of {list(KNOWN_PATHS)}"
    if path == "packed-G1+packed-G2" and batch != 8192:
        return "packed-G1+packed-G2 owns a fixed B8192 workspace and entry point"
    if km is not None and km not in LEGAL_KM:
        return f"km must be one of {list(LEGAL_KM)}, got {km}"
    if batch is not None and batch >= 2048 and km is not None and km > FIXED_MICRO_BATCH:
        return f"every dispatch for B>=2048 asserts micro_batch_size=={FIXED_MICRO_BATCH}; km={km} is unreachable"
    if batch is not None and batch < 2048 and path is not None:
        if path not in SMALL_BAND_ALLOWED_PATHS and not diagnostic:
            return f"B{batch} is in the small-auto band; crossing to {path} requires diagnostic=True first"
    return None


def plan_rebuild_roles(
    changed_files: list[str],
    all_roles: tuple[str, ...] = DEFAULT_ROLES,
) -> list[str]:
    """Return roles requiring rebuild: any change under common/ invalidates all roles."""
    if not changed_files:
        return []
    role_set = set(all_roles)
    touched: list[str] = []
    seen: set[str] = set()
    for raw in changed_files:
        norm = raw.replace("\\", "/").lstrip("./")
        parts = [p for p in norm.split("/") if p]
        if not parts:
            continue
        if "common" in parts:
            return list(all_roles)
        for p in parts:
            if p in role_set and p not in seen:
                seen.add(p)
                touched.append(p)
                break
    return touched


def _sha256_file(path: Path) -> tuple[int, str]:
    raw = path.read_bytes()
    return len(raw), hashlib.sha256(raw).hexdigest()


def stage_native_manifest(
    base_native_dir: Path,
    sources_json: Path,
    built_role_sos: dict[str, Path],
    stage_dir: Path,
) -> Path:
    """Copy baseline + rebuilt `.so` libraries into `stage_dir` and update `SOURCES.json` pins."""
    manifest = json.loads(sources_json.read_text(encoding="utf-8"))
    modules = manifest.get("modules")
    if not isinstance(modules, dict):
        raise ValueError("SOURCES.json missing object field 'modules'")
    stage_dir.mkdir(parents=True, exist_ok=True)

    for role, row in modules.items():
        orig_name = Path(row["file"]).name
        src_so = built_role_sos.get(role)
        if src_so is None:
            src_so = base_native_dir / orig_name
        else:
            src_so = Path(src_so)
        if not src_so.is_file():
            raise FileNotFoundError(f"missing native library for role {role!r}: {src_so}")
        dst_so = stage_dir / orig_name
        if src_so.resolve() != dst_so.resolve():
            shutil.copy2(src_so, dst_so)
        nbytes, digest = _sha256_file(dst_so)
        row["bytes"] = nbytes
        row["sha256"] = digest

    out_manifest = stage_dir / "SOURCES.json"
    out_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_manifest


def extract_moe_resource_usage(log_text: str) -> list[dict[str, Any]]:
    """Parse multi-line `cu-bridge -resource-usage` / `mxcc -Rpass-analysis` compiler output."""
    re_fn = re.compile(r"(?i)function\s+properties\s+for\s+['`]?([A-Za-z0-9_:$<>]+?)['`]?(?::|\s|$)")
    re_stack = re.compile(r"(?i)(\d+)\s+bytes?\s+stack\s+frame")
    re_spill_s = re.compile(r"(?i)(\d+)\s+bytes?\s+spill\s+stores?")
    re_spill_l = re.compile(r"(?i)(\d+)\s+bytes?\s+spill\s+loads?")
    re_mt = re.compile(r"(?i)(?:Used\s+(\d+)\s+MTregisters?|\bMTregisters?\s*[:=]\s*(\d+))")
    re_st = re.compile(r"(?i)(?:(\d+)\s+STregisters?|\bSTregisters?\s*[:=]\s*(\d+))")
    re_smem = re.compile(
        r"(?i)(?:(\d+)\s+bytes?\s+shared(?:\s+mem(?:ory)?)?|\b(?:group_segment_fixed_size|wsm|shared(?:\s+mem(?:ory)?)?)\s*[:=]\s*(\d+))"
    )
    re_warps = re.compile(r"(?i)\bstaticMaxWarps\s*[:=]?\s*(\d+)\b")

    entries: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None

    def _finalize(item: dict[str, Any] | None) -> None:
        if item is None:
            return
        if (
            item["mtregs"] > 0
            or item["stregs"] > 0
            or item["shared_bytes"] > 0
            or item["spill_bytes"] > 0
            or item["stack_frame_bytes"] > 0
            or item["static_max_warps"] > 0
        ):
            item["two_cta_eligible"] = bool(
                item["mtregs"] > 0
                and item["mtregs"] <= 128
                and item["shared_bytes"] <= 65536
                and item["spill_bytes"] == 0
                and item["stack_frame_bytes"] == 0
            )
            entries.append(item)

    for raw in log_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m_fn = re_fn.search(line)
        if m_fn:
            _finalize(cur)
            cur = {
                "kernel": m_fn.group(1),
                "mtregs": 0,
                "stregs": 0,
                "shared_bytes": 0,
                "stack_frame_bytes": 0,
                "spill_bytes": 0,
                "static_max_warps": 0,
                "two_cta_eligible": False,
            }
        elif cur is None and (re_mt.search(line) or re_smem.search(line) or re_warps.search(line)):
            cur = {
                "kernel": f"kernel_{len(entries)}",
                "mtregs": 0,
                "stregs": 0,
                "shared_bytes": 0,
                "stack_frame_bytes": 0,
                "spill_bytes": 0,
                "static_max_warps": 0,
                "two_cta_eligible": False,
            }
        if cur is None:
            continue
        m_stack = re_stack.search(line)
        if m_stack:
            cur["stack_frame_bytes"] = max(cur["stack_frame_bytes"], int(m_stack.group(1)))
        ss = int(m_stack_s.group(1)) if (m_stack_s := re_spill_s.search(line)) else 0
        sl = int(m_stack_l.group(1)) if (m_stack_l := re_spill_l.search(line)) else 0
        if ss or sl:
            cur["spill_bytes"] = max(cur["spill_bytes"], ss + sl)
        m_mt = re_mt.search(line)
        if m_mt:
            val = int(m_mt.group(1) or m_mt.group(2))
            cur["mtregs"] = max(cur["mtregs"], val)
        m_st = re_st.search(line)
        if m_st:
            val = int(m_st.group(1) or m_st.group(2))
            cur["stregs"] = max(cur["stregs"], val)
        m_sm = re_smem.search(line)
        if m_sm:
            val = int(m_sm.group(1) or m_sm.group(2))
            cur["shared_bytes"] = max(cur["shared_bytes"], val)
        m_w = re_warps.search(line)
        if m_w:
            cur["static_max_warps"] = max(cur["static_max_warps"], int(m_w.group(1)))

    _finalize(cur)
    return entries


def verify_moe_qa_report(
    report: dict[str, Any],
    case_batches: list[int],
    *,
    max_rel_l2: float = 0.003,
    min_cosine: float = 0.9999,
    require_poison_graph: bool = True,
    require_zero_host_sync: bool = False,
) -> dict[str, Any]:
    """Validate finiteness, numerical drift, and poisoned CUDA/HIP/MACA Graph replay bitwise QA."""
    rows = report.get("cases") or {}
    failures: list[str] = []
    graph_failed = False
    for b in case_batches:
        key = str(b)
        row = rows.get(key)
        if not isinstance(row, dict):
            failures.append(f"B{b}: missing QA entry")
            continue
        if not row.get("finite", False):
            failures.append(f"B{b}: non-finite output")
            continue
        rel_l2 = float(row.get("relative_l2", math.inf))
        cos = float(row.get("cosine", -math.inf))
        if not (math.isfinite(rel_l2) and rel_l2 <= max_rel_l2):
            failures.append(f"B{b}: relative_l2={rel_l2:.6g} > {max_rel_l2}")
        if not (math.isfinite(cos) and cos >= min_cosine):
            failures.append(f"B{b}: cosine={cos:.6g} < {min_cosine}")
        if require_poison_graph or require_zero_host_sync:
            graph = row.get("graph") or {}
            if not graph.get("passed", False):
                failures.append(f"B{b}: poisoned graph QA did not pass")
                graph_failed = True
            elif not graph.get("bitwise_equal", False):
                failures.append(f"B{b}: poisoned graph replay not bitwise_equal")
                graph_failed = True
            elif require_zero_host_sync:
                if graph.get("sync_violation") is True or graph.get("zero_host_sync") is False:
                    failures.append(f"B{b}: graph_capture host sync violation")
                    graph_failed = True
                elif graph.get("mutated_replay_verified") is False:
                    failures.append(f"B{b}: graph_capture mutated-input copy_ replay failed")
                    graph_failed = True
    out: dict[str, Any] = {"passed": not failures, "checked_batches": list(case_batches), "failures": failures}
    if graph_failed:
        out["error_stage"] = "graph_capture"
    return out


def validate_routing_profile(routing_profile: str, zipf_alpha: float) -> tuple[str, float]:
    prof = (routing_profile or "uniform").strip().lower()
    if prof not in VALID_ROUTING_PROFILES:
        raise ValueError(f"unsupported routing_profile {routing_profile!r}; expected {list(VALID_ROUTING_PROFILES)}")
    alpha = float(zipf_alpha)
    if prof == "zipf" and not (MIN_ZIPF_ALPHA <= alpha <= MAX_ZIPF_ALPHA):
        raise ValueError(f"zipf_alpha must be in [{MIN_ZIPF_ALPHA}, {MAX_ZIPF_ALPHA}], got {alpha}")
    return prof, alpha


def build_moe_routing_skew_spec(
    batch: int,
    *,
    num_experts: int = EXPERTS,
    top_k: int = TOPK,
    routing_profile: str = "zipf",
    zipf_alpha: float = DEFAULT_ZIPF_ALPHA,
    seed: int = 20261226,
    empty_expert_fraction: float = 0.25,
) -> dict[str, Any]:
    """Generate deterministic Zipfian skewed routing assignment stats for MoE batches."""
    prof, alpha = validate_routing_profile(routing_profile, zipf_alpha)
    if prof == "uniform":
        active_est = float(num_experts) * (1.0 - math.pow(1.0 - float(top_k) / float(num_experts), int(batch)))
        return {
            "routing_profile": "uniform",
            "zipf_alpha": None,
            "active_experts": round(active_est, 1),
            "empty_experts": round(float(num_experts) - active_est, 1),
            "imbalance_ratio": 1.0,
        }
    rows = build_zipfian_topk_ids(
        int(batch),
        int(num_experts),
        int(top_k),
        alpha=alpha,
        seed=int(seed) + int(batch),
        empty_expert_fraction=empty_expert_fraction,
    )
    summary = summarize_routing_skew(rows, int(num_experts))
    return {
        "routing_profile": "zipf",
        "zipf_alpha": alpha,
        "active_experts": summary["active_experts"],
        "empty_experts": summary["empty_experts"],
        "max_expert_load": summary["max_expert_load"],
        "mean_active_load": round(summary["mean_active_load"], 2),
        "imbalance_ratio": round(summary["imbalance_ratio"], 2),
        "top1_share": round(summary["top1_share"], 4),
        "top10pct_share": round(summary["top10pct_share"], 4),
        "topk_ids": rows,
    }


def cmd_inspect(args: argparse.Namespace) -> int:
    ids = parse_case_ids(args.cases)
    prof, alpha = validate_routing_profile(getattr(args, "routing_profile", "uniform"), getattr(args, "zipf_alpha", DEFAULT_ZIPF_ALPHA))
    hidden = H7168_HIDDEN_SIZE if getattr(args, "preset", "") == "ds_fp8_block_scale_moe_h7168" else HIDDEN_SIZE
    cases = []
    for cid in ids:
        c = _CASE_BY_ID[cid]
        b = c["batch"]
        skew_info = build_moe_routing_skew_spec(b, routing_profile=prof, zipf_alpha=alpha, seed=20261226)
        skew_info.pop("topk_ids", None)
        cases.append({
            "case": cid,
            "name": c["name"],
            "batch": b,
            "route": c["route"],
            "hidden_size": hidden,
            "routing": skew_info,
            "tensors": [
                {"name": "x", "shape": [b, hidden], "dtype": "bfloat16", "numel": b * hidden},
                {"name": "w1", "shape": [EXPERTS, 2 * INTERMEDIATE_TP4, hidden], "dtype": "float8_e4m3fn", "numel": EXPERTS * 2 * INTERMEDIATE_TP4 * hidden},
                {"name": "w2", "shape": [EXPERTS, hidden, INTERMEDIATE_TP4], "dtype": "float8_e4m3fn", "numel": EXPERTS * hidden * INTERMEDIATE_TP4},
                {"name": "topk_ids", "shape": [b, TOPK], "dtype": "int32", "numel": b * TOPK},
            ],
        })
    print(json.dumps({"available": True, "routing_profile": prof, "zipf_alpha": alpha if prof == "zipf" else None, "smoke_cases": list(SMOKE_CASE_IDS), "cases": cases}))
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    src = Path(args.source)
    out = Path(args.artifact)
    out.parent.mkdir(parents=True, exist_ok=True)
    build_cmd = os.environ.get("C600_MOE_BUILD_CMD", "").strip()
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
    combined_diag = (proc.stdout + "\n" + proc.stderr).strip()
    usage = extract_moe_resource_usage(combined_diag)
    out.with_suffix(out.suffix + ".resources.json").write_text(json.dumps(usage, indent=2), encoding="utf-8")
    if combined_diag:
        out.with_suffix(out.suffix + ".dlink-asm").write_text(combined_diag + "\n", encoding="utf-8")
    return 0


def _run_bench_cli(
    case_ids: list[int],
    report_path: Path,
    *,
    accuracy: bool,
    artifact: Path,
    seed: str,
    samples: int = 5,
    flush_bytes: int = 0,
    routing_profile: str = "uniform",
    zipf_alpha: float = DEFAULT_ZIPF_ALPHA,
    check_graph_capture_flag: bool = False,
    timing_mode: str = "cold",
) -> int:
    prof, alpha = validate_routing_profile(routing_profile, zipf_alpha)
    batches = [str(_CASE_BY_ID[cid]["batch"]) for cid in case_ids]
    env = strip_eval_secrets(dict(os.environ))
    env["KARSI_CAND_ARTIFACT"] = str(artifact)
    env["KARSI_BENCH_SEED"] = str(seed)
    env["KARSI_ROUTING_PROFILE"] = prof
    if prof == "zipf":
        env["KARSI_ZIPF_ALPHA"] = f"{alpha:.3f}"
    if check_graph_capture_flag:
        env["KARSI_CHECK_GRAPH_CAPTURE"] = "1"
    if not accuracy:
        env["KARSI_TIMING_MODE"] = timing_mode
        env["KARSI_PRELOAD_MS"] = "200"
        env["KARSI_CLEAN_L2_FLUSH"] = "1"
    if timing_mode == "warm":
        env["KARSI_FLUSH_BYTES"] = "0"  # also overrides an inherited request
    elif flush_bytes > 0:
        env["KARSI_FLUSH_BYTES"] = str(flush_bytes)
    bench_cmd = env.get("C600_MOE_BENCH_CMD", "").strip()
    if not bench_cmd:
        sys.stderr.write("missing C600_MOE_BENCH_CMD for host MoE evaluation\n")
        return 2
    cmd = [*bench_cmd.split(), "--batches", *batches, "--output", str(report_path)]
    if accuracy:
        cmd.append("--accuracy")
    else:
        cmd.extend(["--samples", str(samples)])
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr or proc.stdout)
    return proc.returncode


def cmd_check_multi(args: argparse.Namespace) -> int:
    ids = parse_case_ids(args.cases)
    batches = [_CASE_BY_ID[cid]["batch"] for cid in ids]
    prof, alpha = validate_routing_profile(getattr(args, "routing_profile", "uniform"), getattr(args, "zipf_alpha", DEFAULT_ZIPF_ALPHA))
    want_gc = bool(getattr(args, "check_graph_capture", False))
    with tempfile.TemporaryDirectory(prefix="karsi-c600-moe-chk-") as td:
        report_path = Path(td) / "accuracy.json"
        rc = _run_bench_cli(
            ids,
            report_path,
            accuracy=True,
            artifact=Path(args.artifact),
            seed=args.seed,
            routing_profile=prof,
            zipf_alpha=alpha,
            check_graph_capture_flag=want_gc,
        )
        if rc != 0:
            return rc
        doc = json.loads(report_path.read_text(encoding="utf-8"))
        qa = verify_moe_qa_report(doc, batches, require_poison_graph=True, require_zero_host_sync=want_gc)
        batch_to_cid = {_CASE_BY_ID[cid]["batch"]: cid for cid in ids}
        mapped_failures = []
        for fmsg in qa.get("failures", []):
            m = re.match(r"^B(\d+):\s*(.*)$", fmsg)
            if m and int(m.group(1)) in batch_to_cid:
                bval = int(m.group(1))
                mapped_failures.append(f"case{batch_to_cid[bval]} (B{bval}): {m.group(2)}")
            else:
                mapped_failures.append(fmsg)
        if not qa["passed"] and mapped_failures:
            sys.stderr.write("check-multi failed: " + " | ".join(mapped_failures) + "\n")
        out_doc: dict[str, Any] = {"passed": qa["passed"], "routing_profile": prof, "qa": qa}
        if qa.get("error_stage"):
            out_doc["error_stage"] = qa["error_stage"]
        print(json.dumps(out_doc))
        return 0 if qa["passed"] else 1


def normalize_bench_cases(
    doc: dict[str, Any],
    case_ids: list[int],
    res_info: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Normalize host MoE timing report (batch-keyed or case-ID-keyed) to adapter `cases` contract."""
    raw_cases = doc.get("cases") or {}
    out_cases: dict[str, dict[str, Any]] = {}
    for cid in case_ids:
        batch_key = str(_CASE_BY_ID[cid]["batch"])
        id_key = str(cid)
        row = raw_cases.get(id_key) if id_key in raw_cases else raw_cases.get(batch_key)
        if not isinstance(row, dict):
            raise ValueError(f"bench-multi missing timing entry for case {cid} (B{batch_key})")
        samples = row.get("samples_us")
        if not isinstance(samples, list) or not samples:
            raise ValueError(f"bench-multi case {cid} (B{batch_key}) missing non-empty samples_us")
        vals = [float(v) for v in samples]
        if not all(math.isfinite(v) and v > 0 for v in vals):
            raise ValueError(f"bench-multi case {cid} (B{batch_key}) has invalid samples_us")
        ordered = sorted(vals)
        mid = len(ordered) // 2
        median_us = ordered[mid] if len(ordered) % 2 == 1 else 0.5 * (ordered[mid - 1] + ordered[mid])
        entry: dict[str, Any] = {
            "samples_us": vals,
            "gpu_event_us": median_us,
        }
        raw_wall = row.get("wall_us", row.get("e2e_us"))
        if raw_wall is not None and math.isfinite(float(raw_wall)) and float(raw_wall) > 0:
            entry["wall_us"] = float(raw_wall)
        if "pre_call_flushes" in row:
            entry["pre_call_flushes"] = int(row["pre_call_flushes"])
        if res_info:
            entry["n_regs"] = max((int(r.get("mtregs", 0)) for r in res_info), default=0)
            entry["n_spills"] = sum(int(r.get("spill_bytes", 0)) for r in res_info)
            entry["shared_bytes"] = max((int(r.get("shared_bytes", 0)) for r in res_info), default=0)
        out_cases[id_key] = entry
    return {"cases": out_cases}


def _timing_mode(args: argparse.Namespace) -> str:
    return "cold" if (getattr(args, "timing_mode", "") or "cold") == "cold" else "warm"


def cmd_bench_multi(args: argparse.Namespace) -> int:
    ids = parse_case_ids(args.cases)
    artifact = Path(args.artifact)
    prof, alpha = validate_routing_profile(getattr(args, "routing_profile", "uniform"), getattr(args, "zipf_alpha", DEFAULT_ZIPF_ALPHA))
    res_path = artifact.with_suffix(artifact.suffix + ".resources.json")
    res_info: list[dict[str, Any]] | None = None
    if res_path.is_file():
        res_info = json.loads(res_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="karsi-c600-moe-bench-") as td:
        report_path = Path(td) / "perf.json"
        rc = _run_bench_cli(
            ids,
            report_path,
            accuracy=False,
            artifact=artifact,
            seed=args.seed,
            samples=args.samples,
            flush_bytes=int(getattr(args, "flush_bytes", 0) or 0),
            routing_profile=prof,
            zipf_alpha=alpha,
            timing_mode=_timing_mode(args),
        )
        if rc != 0:
            return rc
        doc = json.loads(report_path.read_text(encoding="utf-8"))
        try:
            normalized = normalize_bench_cases(doc, ids, res_info=res_info)
        except ValueError as exc:
            sys.stderr.write(f"{exc}\n")
            return 1
        if _timing_mode(args) == "warm" and any(e.get("pre_call_flushes", 0) > 0 for e in normalized["cases"].values()):
            sys.stderr.write("bench-multi: host benchmark flushed in warm timing mode\n")
            return 1
        normalized["routing_profile"] = prof
        if prof == "zipf":
            normalized["zipf_alpha"] = alpha
        print(json.dumps(normalized))
        return 0


def cmd_bench_single(args: argparse.Namespace) -> int:
    import io
    from contextlib import redirect_stdout

    cid = int(args.case)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cmd_bench_multi(argparse.Namespace(
            artifact=args.artifact,
            cases=str(cid),
            seed=args.seed,
            samples=args.samples,
            flush_bytes=int(getattr(args, "flush_bytes", 0) or 0),
            routing_profile=getattr(args, "routing_profile", "uniform"),
            zipf_alpha=getattr(args, "zipf_alpha", DEFAULT_ZIPF_ALPHA),
            timing_mode=_timing_mode(args),
        ))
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
    batch = int(spec["batch"])
    with tempfile.TemporaryDirectory(prefix="karsi-c600-moe-prof-") as td:
        td_path = Path(td)
        cache_dir = Path(args.cache_dir) if getattr(args, "cache_dir", "") else td_path
        cache_dir.mkdir(parents=True, exist_ok=True)
        if getattr(args, "artifact", ""):
            artifact = Path(args.artifact)
        else:
            artifact = td_path / "cand_moe_profile.bin"
            rc_c = cmd_compile(argparse.Namespace(source=args.source, artifact=str(artifact)))
            if rc_c != 0:
                return rc_c
        asm_src = artifact.with_suffix(artifact.suffix + ".dlink-asm")
        if asm_src.is_file() and getattr(args, "cache_dir", ""):
            dst_asm = cache_dir / "candidate.dlink-asm"
            dst_asm.write_text(asm_src.read_text(encoding="utf-8"), encoding="utf-8")

        res_info: list[dict[str, Any]] = []
        res_path = artifact.with_suffix(artifact.suffix + ".resources.json")
        if res_path.is_file():
            res_info = json.loads(res_path.read_text(encoding="utf-8"))

        report_path = td_path / "moe_profile_perf.json"
        rc = _run_bench_cli([cid], report_path, accuracy=False, artifact=artifact, seed=args.seed, samples=3)
        if rc != 0:
            return rc
        doc = json.loads(report_path.read_text(encoding="utf-8"))
        normalized = normalize_bench_cases(doc, [cid], res_info=res_info or None)
        entry = normalized["cases"][str(cid)]
        vals = sorted(float(v) for v in entry["samples_us"])
        med_us = vals[len(vals) // 2]

        # Estimate active experts under uniform top-k expectation: E*(1 - (1 - TOPK/E)^B).
        active_experts = EXPERTS * (1.0 - math.pow(1.0 - TOPK / EXPERTS, batch))
        weight_bytes = active_experts * (3 * INTERMEDIATE_TP4 * HIDDEN_SIZE)
        act_bytes = batch * HIDDEN_SIZE * 4.0 + batch * TOPK * INTERMEDIATE_TP4 * 6.0
        traffic_bytes = weight_bytes + act_bytes
        flops = 2.0 * batch * TOPK * (3 * INTERMEDIATE_TP4 * HIDDEN_SIZE)
        gbps = (traffic_bytes / (med_us * 1e-6) / 1e9) if med_us > 0 else 0.0
        tflops = (flops / (med_us * 1e-6) / 1e12) if med_us > 0 else 0.0
        parts = [
            f"case {cid} ({spec['name']} B={batch} active_E~{active_experts:.1f}/{EXPERTS}): "
            f"gpu_event_us={med_us:.1f}us, ~{traffic_bytes/1e6:.2f}MB est traffic, {gbps:.0f} GB/s, {tflops:.2f} TFLOPS"
        ]
        raw_cases = doc.get("cases") or {}
        raw_row = raw_cases.get(str(cid)) if str(cid) in raw_cases else raw_cases.get(str(batch))
        subk = (raw_row or {}).get("subkernels") or (raw_row or {}).get("kernels") or []
        if isinstance(subk, list) and subk:
            sub_pairs = [
                (str(k.get("name") or f"k{i}"), float(k.get("duration_us", 0.0) or 0.0))
                for i, k in enumerate(subk)
                if isinstance(k, dict) and float(k.get("duration_us", 0.0) or 0.0) > 0
            ]
            tot_sub = sum(v for _, v in sub_pairs)
            if tot_sub > 0:
                sub_pairs.sort(key=lambda kv: (-kv[1], kv[0]))
                parts.append(
                    "hotspots: " + ", ".join(f"{kn}={100.0*ku/tot_sub:.1f}% ({ku:.1f}us)" for kn, ku in sub_pairs[:4])
                )
        if res_info:
            k_res = [
                f"{r.get('kernel', '?')}(mtreg={r.get('mtregs', 0)},streg={r.get('stregs', 0)},spill={r.get('spill_bytes', 0)}B,wsm={r.get('shared_bytes', 0)}B)"
                for r in res_info[:4]
            ]
            parts.append("maca_kernels: " + ", ".join(k_res))
        print("; ".join(parts))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="C600 Soft-FP8 prefill_moe tiered adapter bridge.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect")
    p_ins.add_argument("--cases", default="")
    p_ins.add_argument("--routing-profile", choices=list(VALID_ROUTING_PROFILES), default="uniform")
    p_ins.add_argument("--zipf-alpha", type=float, default=DEFAULT_ZIPF_ALPHA)
    p_ins.add_argument("--preset", default="")
    p_ins.set_defaults(func=cmd_inspect)

    p_cmp = sub.add_parser("compile")
    p_cmp.add_argument("--source", required=True)
    p_cmp.add_argument("--artifact", required=True)
    p_cmp.set_defaults(func=cmd_compile)

    p_chk = sub.add_parser("check-multi")
    p_chk.add_argument("--artifact", required=True)
    p_chk.add_argument("--cases", default="")
    p_chk.add_argument("--seed", default="0")
    p_chk.add_argument("--routing-profile", choices=list(VALID_ROUTING_PROFILES), default="uniform")
    p_chk.add_argument("--zipf-alpha", type=float, default=DEFAULT_ZIPF_ALPHA)
    p_chk.add_argument("--check-graph-capture", action="store_true")
    p_chk.set_defaults(func=cmd_check_multi)

    p_bs = sub.add_parser("bench-single")
    p_bs.add_argument("--artifact", required=True)
    p_bs.add_argument("--case", type=int, required=True)
    p_bs.add_argument("--seed", default="0")
    p_bs.add_argument("--samples", type=int, default=5)
    p_bs.add_argument("--flush-bytes", type=int, default=0)
    p_bs.add_argument("--timing-mode", default="cold")
    p_bs.add_argument("--routing-profile", choices=list(VALID_ROUTING_PROFILES), default="uniform")
    p_bs.add_argument("--zipf-alpha", type=float, default=DEFAULT_ZIPF_ALPHA)
    p_bs.set_defaults(func=cmd_bench_single)

    p_bm = sub.add_parser("bench-multi")
    p_bm.add_argument("--artifact", required=True)
    p_bm.add_argument("--cases", default="")
    p_bm.add_argument("--seed", default="0")
    p_bm.add_argument("--samples", type=int, default=5)
    p_bm.add_argument("--flush-bytes", type=int, default=0)
    p_bm.add_argument("--timing-mode", default="cold")
    p_bm.add_argument("--routing-profile", choices=list(VALID_ROUTING_PROFILES), default="uniform")
    p_bm.add_argument("--zipf-alpha", type=float, default=DEFAULT_ZIPF_ALPHA)
    p_bm.set_defaults(func=cmd_bench_multi)

    p_pr = sub.add_parser("profile")
    p_pr.add_argument("--source", default="")
    p_pr.add_argument("--artifact", default="")
    p_pr.add_argument("--case", type=int, required=True)
    p_pr.add_argument("--seed", default="0")
    p_pr.add_argument("--cache-dir", default="")
    p_pr.set_defaults(func=cmd_profile)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
