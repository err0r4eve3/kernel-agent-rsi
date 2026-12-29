#!/usr/bin/env python3
"""Zero-dependency RSI helper kit for AKA forks.

Provides:
  1. Importable evaluation guards for judge.py / atrex-bench:
     - power_of_two_fullscale_divisor (exact 2^k IEEE-754 exponent shift)
     - check_storage_and_layout (pre-clone aliasing, dtype, stride checks)
     - abba_round_schedule & recommended_l2_flush_bytes
  2. `export-wiki`: converts karsi kb/curated/*.json to strict AKA clean-1.3 JSON.
  3. `query-kb`: pure-Python BM25 retriever with arch/wave/signal veto & Q1/Q2 rerank.
  4. `bundle`: builds standalone shareable tarball aka-rsi-share-kit.tar.gz.

Pure Python 3 stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import tarfile
from collections import Counter
from email.utils import parsedate_to_datetime
from pathlib import Path
import struct
import time
from typing import Any

# ---------------------------------------------------------------- eval guards


def power_of_two_fullscale_divisor(max_abs: float, is_low_precision: bool = True) -> float:
    """Return exact power-of-two divisor 2^k for floating-point Oracle normalization.

    Shifts only IEEE-754 exponent bits, preserving mantissas, cosine similarity, and
    signed ULP ratios while preventing high-magnitude BF16 (e.g. |out|>=8, 1 ULP=0.0625)
    from triggering false Oracle rejections.
    """
    if not math.isfinite(max_abs) or max_abs <= 0.0:
        return 1.0
    threshold = 1.0 if is_low_precision else 64.0
    if max_abs <= threshold:
        return 1.0
    return float(2.0 ** math.ceil(math.log2(max_abs)))


def _tensor_byte_span(t: Any) -> tuple[int, int] | None:
    try:
        storage = t.untyped_storage()
        base_ptr = int(storage.data_ptr())
        elem_size = int(t.element_size())
        if hasattr(t, "storage_offset"):
            start = base_ptr + int(t.storage_offset()) * elem_size
        else:
            start = int(t.data_ptr())
        nbytes = int(t.numel()) * elem_size
        if nbytes <= 0:
            return None
        return (start, start + nbytes)
    except Exception:
        return None


def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def check_storage_and_layout(cand_out: Any, inputs: list[Any], ref_out: Any) -> list[str]:
    """Validate dtype, shape, stride, and storage non-overlap BEFORE .clone()."""
    errs: list[str] = []
    if getattr(cand_out, "dtype", None) != getattr(ref_out, "dtype", None):
        errs.append(f"dtype mismatch: got {getattr(cand_out, 'dtype', None)}, want {getattr(ref_out, 'dtype', None)}")
    if tuple(getattr(cand_out, "shape", ())) != tuple(getattr(ref_out, "shape", ())):
        errs.append(f"shape mismatch: got {tuple(getattr(cand_out, 'shape', ()))}, want {tuple(getattr(ref_out, 'shape', ()))}")
    if hasattr(cand_out, "stride") and hasattr(ref_out, "stride"):
        if tuple(cand_out.stride()) != tuple(ref_out.stride()):
            errs.append(f"stride mismatch: got {tuple(cand_out.stride())}, want {tuple(ref_out.stride())}")
    cand_span = _tensor_byte_span(cand_out)
    if cand_span is not None:
        ref_span = _tensor_byte_span(ref_out)
        if ref_span is not None and _spans_overlap(cand_span, ref_span):
            errs.append("storage_overlap: candidate output aliases reference output buffer")
        for idx, inp in enumerate(inputs):
            inp_span = _tensor_byte_span(inp)
            if inp_span is not None and _spans_overlap(cand_span, inp_span):
                errs.append(f"storage_overlap: candidate output aliases input[{idx}] buffer")
    return errs


def abba_round_schedule(pairs: int = 4) -> list[int]:
    """Return balanced A-B-B-A order (0=baseline, 1=candidate) to cancel drift."""
    out: list[int] = []
    for _ in range(max(1, pairs)):
        out.extend([0, 1, 1, 0])
    return out


def recommended_l2_flush_bytes(l2_bytes: int = 0) -> int:
    """Return L2 cache flush size: clamp(4 * L2, 8 MiB, 256 MiB), defaulting to 256 MiB."""
    if l2_bytes <= 0:
        return 256 * 1024 * 1024
    return min(max(4 * int(l2_bytes), 8 * 1024 * 1024), 256 * 1024 * 1024)


# ------------------------------------------------------------- KB & wiki math

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text or "")]


def infer_wave_mode(arch: str) -> str:
    a = (arch or "").strip().lower()
    if any(k in a for k in ("maca", "c500", "c550", "c600", "metax", "cdna", "gfx9")):
        return "wave64"
    if any(k in a for k in ("gfx11", "gfx12", "rdna", "sm_", "sm7", "sm8", "sm9", "sm10", "sm12", "cuda", "ampere", "hopper", "blackwell")):
        return "wave32"
    return ""


def _norm_arch_token(s: str) -> str:
    t = (s or "").strip().lower().replace("sm_", "sm")
    parts = [p for p in re.split(r"[-/_\s]+", t) if p]
    for p in parts:
        if p.startswith("gfx") and len(p) >= 5:
            return p
        if p.startswith("sm") and len(p) >= 4 and p[2].isdigit():
            return p
        if p in ("c500", "c550", "c600") or p.startswith("mxc"):
            return p
    for p in parts:
        if p in ("rdna3", "rdna4", "cdna2", "cdna3", "maca", "metax", "rocm", "hip", "cuda", "nvidia"):
            return p
    return t


def _arch_allowed(card_arch: list[str], req_arch: str) -> tuple[bool, bool]:
    if not req_arch:
        return (True, False)
    want = _norm_arch_token(req_arch)
    if not card_arch:
        return (True, False)
    for raw in card_arch:
        ca = _norm_arch_token(raw)
        if ca in ("generic", "any", ""):
            return (True, False)
        if ca == want:
            return (True, True)
        if want.startswith("gfx11") and ca in ("rdna3", "rocm", "amd"):
            return (True, False)
        if want.startswith("gfx94") and ca in ("cdna3", "rocm", "amd"):
            return (True, False)
        if want.startswith("sm") and len(want) >= 4 and want[2].isdigit() and ca in ("cuda", "nvidia"):
            return (True, False)
        if want in ("c500", "c550", "c600", "maca", "metax") and ca in ("maca", "metax", "c600"):
            return (True, False)
    return (False, False)


def _wave_allowed(card_wave: str, req_wave: str) -> bool:
    cw = (card_wave or "").strip().lower()
    rw = (req_wave or "").strip().lower()
    if not cw or not rw or cw == "any":
        return True
    return cw == rw


def _signal_veto_ok(card_id: str, req_signals: list[str], query_low: str, qset: set[str], active_signals: set[str]) -> bool:
    if not req_signals:
        return True
    if card_id and card_id.lower() in query_low:
        return True
    for req in req_signals:
        rl = req.strip().lower()
        if not rl:
            continue
        if rl in active_signals or rl in qset:
            return True
        if rl == "mla_latent_kv" and (qset & {"mla", "kv_lora_rank", "ckv", "kpe", "latent"}):
            return True
        if rl in ("precision_fail", "high_cancellation") and (qset & {"dual", "triple", "residual", "ulp", "cancellation"}):
            return True
    return False


def _parse_list_val(raw: str) -> list[str]:
    s = raw.strip().strip("[]")
    return [tok.strip().strip("\"'") for tok in s.split(",") if tok.strip().strip("\"'")]


def _load_kb_cards(kb_dir: Path) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    for p in sorted(kb_dir.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        name_low = p.name.lower()
        if name_low == "index.json" or name_low == "notice.md":
            continue
        if p.suffix.lower() == ".json":
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(raw, dict):
                continue
            applies = raw.get("applies_to") or {}
            wc = raw.get("when_conditions") or {}
            payload = raw.get("payload") or {}
            ace = raw.get("ace_counters") or {}
            cid = str(raw.get("wiki_id") or raw.get("id") or p.stem)
            content_parts = [
                str(raw.get("index_summary") or raw.get("summary") or ""),
                str(payload.get("mechanism") or ""),
                str(payload.get("procedure_or_alternative") or ""),
                str(payload.get("symptom_or_when_to_use") or ""),
                str(payload.get("memory_and_do_no_harm_contract") or ""),
            ]
            cards.append({
                "id": cid,
                "title": cid.split("::")[-1].replace(".", " "),
                "card_type": str(raw.get("type") or raw.get("card_type") or "technique-card"),
                "stage": str(raw.get("stage") or "").lower(),
                "arch": [str(a).lower() for a in (applies.get("arch") or [])],
                "wave_mode": str(applies.get("wave_mode") or "").lower(),
                "cost_veto": str(raw.get("cost_veto") or wc.get("cost_veto") or ""),
                "requires_signals": [str(x) for x in (raw.get("requires_signals") or wc.get("requires_signals") or [])],
                "bottleneck_tags": [str(x) for x in (raw.get("bottleneck_tags") or wc.get("bottleneck_tags") or [])],
                "status": str(raw.get("status") or "validated"),
                "when_narrow": str(wc.get("when_narrow") or ""),
                "summary": str(raw.get("index_summary") or raw.get("summary") or ""),
                "helpful": int(ace.get("helpful") or 0),
                "harmful": int(ace.get("harmful") or 0),
                "failure_category": str(payload.get("failure_category") or ""),
                "content": "\n".join(x for x in content_parts if x),
                "path": str(p),
            })
        elif p.suffix.lower() == ".md":
            text = p.read_text(encoding="utf-8", errors="ignore")
            meta: dict[str, Any] = {
                "id": p.stem,
                "title": p.stem,
                "card_type": "",
                "stage": "",
                "arch": [],
                "wave_mode": "",
                "cost_veto": "",
                "requires_signals": [],
                "bottleneck_tags": [],
                "status": "",
                "when_narrow": "",
                "summary": "",
                "helpful": 0,
                "harmful": 0,
                "failure_category": "",
                "path": str(p),
            }
            body = text
            if text.startswith("---\n") and "\n---" in text[4:]:
                fm, rest = text[4:].split("\n---", 1)
                body = rest.lstrip("\n")
                for ln in fm.splitlines():
                    ln = ln.strip()
                    if ln.startswith("id:"):
                        meta["id"] = ln[3:].strip()
                    elif ln.startswith("title:"):
                        meta["title"] = ln[6:].strip()
                    elif ln.startswith("arch:"):
                        meta["arch"] = [x.lower() for x in _parse_list_val(ln[5:])]
                    elif ln.startswith("wave_mode:"):
                        meta["wave_mode"] = ln[10:].strip().lower()
                    elif ln.startswith("card_type:"):
                        meta["card_type"] = ln[10:].strip()
                    elif ln.startswith("type:") and not meta["card_type"]:
                        meta["card_type"] = ln[5:].strip()
                    elif ln.startswith("stage:"):
                        meta["stage"] = ln[6:].strip().lower()
                    elif ln.startswith("cost_veto:"):
                        meta["cost_veto"] = ln[10:].strip().strip("\"'")
                    elif ln.startswith("requires_signals:"):
                        meta["requires_signals"] = _parse_list_val(ln[17:])
                    elif ln.startswith("bottleneck_tags:"):
                        meta["bottleneck_tags"] = _parse_list_val(ln[16:])
                    elif ln.startswith("status:"):
                        meta["status"] = ln[7:].strip()
                    elif ln.startswith("summary:"):
                        meta["summary"] = ln[8:].strip()
                    elif ln.startswith("when_narrow:"):
                        meta["when_narrow"] = ln[12:].strip()
                    elif ln.startswith("helpful:"):
                        try:
                            meta["helpful"] = int(ln[8:].strip())
                        except ValueError:
                            pass
                    elif ln.startswith("harmful:"):
                        try:
                            meta["harmful"] = int(ln[8:].strip())
                        except ValueError:
                            pass
            for ln in body.splitlines():
                if ln.startswith("# ") and meta["title"] == p.stem:
                    meta["title"] = ln[2:].strip()
                    break
            meta["content"] = body
            cards.append(meta)
    return cards


def query_kb(
    kb_dir: Path,
    query: str,
    arch: str = "",
    stage: str = "",
    signals: list[str] | None = None,
    dominant_bound: str = "",
    limit: int = 3,
    max_chars: int = 360,
) -> list[dict[str, Any]]:
    """Pure-Python BM25 retrieval with arch/wave/signal global veto and Q1/Q2 rerank."""
    cards = _load_kb_cards(kb_dir)
    if not cards:
        return []
    qtoks = _tokenize(query)
    if not qtoks:
        return []
    qset = set(qtoks)
    query_low = query.lower()
    eff_wave = infer_wave_mode(arch)
    active_signals = {s.strip().lower() for s in (signals or []) if s.strip()}

    tfs: list[Counter[str]] = []
    df: Counter[str] = Counter()
    dls: list[int] = []
    for c in cards:
        txt = " ".join([
            c["id"],
            c["title"],
            " ".join(c["arch"]),
            c["wave_mode"],
            c["card_type"],
            c["when_narrow"],
            c["summary"],
            c["content"],
        ])
        toks = _tokenize(txt)
        tf = Counter(toks)
        tfs.append(tf)
        dls.append(len(toks))
        for tok in tf:
            df[tok] += 1
    n = float(len(cards))
    avg_dl = (sum(dls) / n) if n > 0 else 1.0
    k1, b = 1.2, 0.75

    hits: list[dict[str, Any]] = []
    for i, c in enumerate(cards):
        allowed, exact = _arch_allowed(c["arch"], arch)
        if not allowed:
            continue
        if not _wave_allowed(c["wave_mode"], eff_wave):
            continue
        if not _signal_veto_ok(c["id"], c["requires_signals"], query_low, qset, active_signals):
            continue
        score = 0.0
        for qt in set(qtoks):
            tf_v = float(tfs[i].get(qt, 0))
            if tf_v <= 0:
                continue
            df_v = float(df.get(qt, 0))
            idf = math.log((n - df_v + 0.5) / (df_v + 0.5) + 1.0)
            score += idf * (tf_v * (k1 + 1.0)) / (tf_v + k1 * (1.0 - b + b * dls[i] / avg_dl))
        if score <= 0:
            continue
        if exact:
            score *= 1.5
        st = (stage or "").strip().lower()
        if st in ("draft", "q1", "q1_draft"):
            if c["stage"] in ("q1_draft", "draft"):
                score *= 1.30
            elif c["stage"] in ("q2_refine", "refine"):
                score *= 0.72
        elif st in ("refine", "q2", "q2_refine"):
            if c["stage"] in ("q2_refine", "refine"):
                score *= 1.15
        if dominant_bound and any(bt.upper() == dominant_bound.strip().upper() for bt in c["bottleneck_tags"]):
            score *= 1.45
        ct = c["card_type"].lower()
        if ct in ("technique-card", "symptom-card"):
            score *= 1.08
        elif ct == "anti-strategy":
            score *= 1.05
        elif ct == "doc":
            score *= 0.92
        if c["status"].lower() in ("reference_only_needs_revalidation", "stale_pending_probe_reverify"):
            score *= 0.80
        if c["helpful"] > c["harmful"]:
            tot = float(c["helpful"] + c["harmful"])
            score *= 1.0 + 0.35 * min(1.0, tot / 8.0) * (float(c["helpful"] - c["harmful"]) / tot)
        elif c["harmful"] > c["helpful"]:
            score *= 0.65 ** float(c["harmful"] - c["helpful"])
            if c["harmful"] >= 3 and c["helpful"] == 0:
                score *= 0.25

        snip = (c["summary"] or c["content"]).replace("\n", " ").strip()
        if c["cost_veto"]:
            snip = f"COST_VETO: {c['cost_veto']} | {snip}"
        if len(snip) > max_chars:
            snip = snip[: max_chars - 3].rstrip() + "..."
        hits.append({
            "id": c["id"],
            "title": c["title"],
            "card_type": c["card_type"],
            "stage": c["stage"],
            "arch": c["arch"],
            "cost_veto": c["cost_veto"],
            "requires_signals": c["requires_signals"],
            "score": round(score, 4),
            "snippet": snip,
        })
    hits.sort(key=lambda h: (-h["score"], h["id"]))
    return hits[: max(1, limit)]


# --------------------------------------------------- AKA clean-1.3 exporter

def _map_clean13_scope(applies: dict[str, Any], raw_id: str) -> tuple[str, str, str, str]:
    """Return (vendor, arch, product, target_label) strictly inside clean-1.3 enums."""
    archs = [str(a).lower() for a in (applies.get("arch") or [])]
    joined = " ".join(archs + [raw_id.lower()])
    if any(k in joined for k in ("sm80", "sm_80", "ampere")):
        return ("nvidia", "ampere", "any", "NVIDIA Ampere (sm_80 / A100)")
    if any(k in joined for k in ("sm90", "sm_90", "hopper")):
        return ("nvidia", "hopper", "any", "NVIDIA Hopper (sm_90 / H100)")
    if any(k in joined for k in ("gfx1100", "rdna3")):
        return ("amd", "generic", "gfx1100", "AMD RDNA3 (gfx1100 / wave32)")
    if any(k in joined for k in ("gfx942", "cdna3", "mi300", "mi308")):
        return ("amd", "cdna3", "any", "AMD CDNA3 (gfx942 / wave64)")
    if any(k in joined for k in ("maca", "c500", "c600", "metax")):
        return ("generic", "generic", "maca", "MACA / C600 (wave64)")
    return ("generic", "generic", "any", "Generic GPU (Triton/CUDA/ROCm)")


def _map_clean13_dsl(applies: dict[str, Any]) -> str:
    dsls = [str(d).lower() for d in (applies.get("dsl") or [])]
    for d in dsls:
        if d in ("cuda", "cutedsl", "flydsl", "gluon", "triton", "tilelang", "aiter", "any"):
            return d
    return "triton"


def _map_clean13_family(applies: dict[str, Any]) -> str:
    ops = " ".join(str(x).lower() for x in (applies.get("operators") or []))
    if "mla" in ops or "attention" in ops or "flash" in ops:
        return "attention"
    if "moe" in ops or "routing" in ops:
        return "moe"
    if "norm" in ops:
        return "norm"
    if "rope" in ops:
        return "rope"
    if "gemm" in ops or "matmul" in ops:
        return "gemm-projection"
    if "delta" in ops or "recurrent" in ops or "gdn" in ops:
        return "ssm-linear-attention"
    return "any"


def _sanitize_clean13_text(text: str) -> str:
    # Keep records free of local paths, contributor handles, and repo-specific prefixes.
    out = re.sub(r"karsi::", "", text or "")
    out = re.sub(r"/Users/\S+", "<local-path>", out)
    return out.strip()


def _clean13_id(raw_id: str, vendor: str, arch: str, dsl: str) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", raw_id.replace("karsi::", "").replace("::", ".").lower()).strip(".-")
    if not slug.startswith(vendor + "."):
        slug = f"{vendor}.{arch}.{dsl}.{slug}"
    return slug


def convert_card_to_clean13(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Convert one karsi kb/curated/*.json record to strict AKA clean-1.3 schema."""
    raw_id = str(raw.get("wiki_id") or raw.get("id") or "")
    if not raw_id:
        return None
    card_type = str(raw.get("type") or "technique-card")
    if card_type not in ("technique-card", "anti-strategy"):
        card_type = "technique-card"
    applies = raw.get("applies_to") or {}
    wc = raw.get("when_conditions") or {}
    payload_in = raw.get("payload") or {}

    vendor, arch, product, target_label = _map_clean13_scope(applies, raw_id)
    dsl = _map_clean13_dsl(applies)
    family = _map_clean13_family(applies)
    cid = _clean13_id(raw_id, vendor, arch, dsl)
    summary = _sanitize_clean13_text(str(raw.get("index_summary") or raw_id))
    cost_veto = _sanitize_clean13_text(str(raw.get("cost_veto") or wc.get("cost_veto") or ""))
    req_signals = [str(s) for s in (raw.get("requires_signals") or wc.get("requires_signals") or [])]
    btags = [str(s) for s in (raw.get("bottleneck_tags") or wc.get("bottleneck_tags") or [])]
    when_narrow = _sanitize_clean13_text(str(wc.get("when_narrow") or ""))
    when_broad = _sanitize_clean13_text(str(wc.get("when_broad") or ""))
    mechanism = _sanitize_clean13_text(str(payload_in.get("mechanism") or ""))
    procedure = _sanitize_clean13_text(str(payload_in.get("procedure_or_alternative") or ""))
    symptom = _sanitize_clean13_text(str(payload_in.get("symptom_or_when_to_use") or ""))
    contract = _sanitize_clean13_text(str(payload_in.get("memory_and_do_no_harm_contract") or ""))

    caveats: list[str] = []
    if cost_veto:
        caveats.append(f"COST_VETO: {cost_veto}")
    if req_signals:
        caveats.append(f"REQUIRES_SIGNALS: {', '.join(req_signals)} (do not apply unconditionally).")
    if contract:
        caveats.append(contract)

    if card_type == "anti-strategy":
        cond: dict[str, Any] = {"toolchain": dsl}
        if arch != "generic":
            cond["sm_arch"] = arch
        elif product != "any":
            cond["sm_arch"] = product
        dtypes = [str(d) for d in (applies.get("dtypes") or []) if d]
        if dtypes:
            cond["dtype"] = dtypes[0]
        if when_narrow:
            cond["shape_regime"] = when_narrow[:120]
        mech_text = mechanism or summary
        payload: dict[str, Any] = {
            "goal": f"Avoid known trap on {target_label}: {summary[:120]}",
            "problem": {"target": target_label, "statement": symptom or summary},
            "attempted": symptom or summary,
            "verdict": "performance-ceiling" if not req_signals else "accuracy-gate/ceiling",
            "lesson": procedure or contract or summary,
            "established_fact": {
                "condition": cond,
                "mechanism": mech_text,
            },
        }
        rank = {"score": 0.45, "tier": "cautionary"}
    else:
        when_str = " ".join(x for x in (when_narrow, when_broad) if x) or summary
        if req_signals:
            when_str = f"[Requires signals: {', '.join(req_signals)}] {when_str}"
        payload = {
            "goal": f"Reusable optimization technique on {target_label}: {summary[:120]}",
            "problem": {"target": target_label, "statement": symptom or summary},
            "technique": raw_id.split("::")[-1].replace(".", " "),
            "what": " ".join(x for x in (summary, mechanism) if x),
            "when": when_str,
            "caveats": caveats,
        }
        if procedure:
            payload["implementation"] = {
                "snippet": procedure,
                "format": "source (verbatim)",
            }
        rank = {"score": 0.55, "tier": "provisional"}

    triggers = [when_narrow or summary]
    if req_signals:
        triggers.append(f"Only unlock when signals present: {', '.join(req_signals)}")

    raw_ev_in = raw.get("evidence") if isinstance(raw.get("evidence"), dict) else {}
    prov_in = raw.get("provenance") if isinstance(raw.get("provenance"), dict) else {}
    measured_ev = prov_in.get("measured_evidence") if isinstance(prov_in.get("measured_evidence"), dict) else {}
    raw_ev_data = dict(raw_ev_in.get("raw") or measured_ev or {})
    if raw_ev_data:
        ev_summary_in = raw_ev_in.get("summary") if isinstance(raw_ev_in.get("summary"), dict) else {}
        ev_confidence = str(ev_summary_in.get("confidence") or "measured")
    elif str(raw.get("status") or "").strip().lower() == "reference":
        ev_confidence = "reference"
    else:
        ev_confidence = "unverified"

    return {
        "schema": "clean-1.3",
        "id": cid,
        "type": card_type,
        "level": "generic" if arch == "generic" and product == "any" else "cross-operator",
        "status": "active",
        "episode_key": f"{arch}|{dsl}|shared|{cid}",
        "retrieval": {
            "scope": {
                "vendor": vendor,
                "arch": arch,
                "product": product,
                "dsl": dsl,
                "operator_family": None,
                "operators": [],
                "shape_signature": {},
            },
            "generality": {
                "arch": arch,
                "language": dsl,
                "workload_family": family,
            },
            "signals": {
                "metrics": {},
                "shape_regime": {"predicate": "*", "var_axes": []},
                "symptoms": btags + req_signals,
            },
            "technique_tags": sorted(set([family] + [t.lower() for t in btags[:4]])),
            "triggers": triggers,
        },
        "payload": payload,
        "evidence": {
            "summary": {"confidence": ev_confidence},
            "raw": raw_ev_data,
        },
        "worth": {
            "rank": rank,
            "gain": {"basis": "qualitative", "kind": "none", "pct": None, "metrics": []},
        },
    }


def export_wiki_dir(kb_dir: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for p in sorted(kb_dir.glob("*.json")):
        if p.name.lower() == "index.json":
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        rec = convert_card_to_clean13(raw)
        if rec is None:
            continue
        dst = out_dir / f"{rec['id']}.json"
        dst.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(dst)
    return written


def classify_gateway_429(detail: str, status: int | None = None, retry_after: str | int | None = None) -> dict[str, Any]:
    """Classify HTTP 429 errors into hard quota exhaustion vs transient rate limit with Retry-After."""
    msg = str(detail)
    if status is None:
        codes = re.findall(r"""\b(?:last status|status(?:[ _]code)?|http(?:/\d+(?:\.\d+)?)?)["' :=]+([45]\d\d)\b""", msg, re.I)
        if codes:
            status = int(codes[-1])
        elif re.search(r"\b429\s+too many requests\b|\b(?:rate_limit_exceeded|insufficient_quota)\b", msg, re.I):
            status = 429
    if status != 429:
        return {"is_429": False, "hard_quota": False, "retryable": False, "retry_after_seconds": None}
    if retry_after is None:
        m = re.search(r"""retry-after["'\s:=]+(\d+\b|[A-Za-z]{3},\s*\d{1,2}\s+\w+\s+\d{4}\s+[\d:]+\s+GMT)""", msg, re.I)
        if m:
            retry_after = m.group(1)
    wait_s: int | None = None
    if retry_after is not None:
        val = str(retry_after).strip()
        if re.fullmatch(r"\d+", val):
            wait_s = int(val)
        else:
            try:
                dt = parsedate_to_datetime(val)
                if dt.tzinfo is not None:
                    wait_s = max(0, math.ceil(dt.timestamp() - time.time()))
            except (TypeError, ValueError, OverflowError, OSError):
                wait_s = None
    hard_quota = bool(re.search(
        r"insufficient[_ ]quota|billing_hard_limit_reached|budget[_ ]?(?:has been )?exceeded|"
        r"(?:insufficient|out of) (?:credits|balance)|exceeded your current quota.{0,80}billing",
        msg,
        re.I,
    ))
    return {"is_429": True, "hard_quota": hard_quota, "retryable": not hard_quota, "retry_after_seconds": wait_s}


def is_malformed_tool_json_error(detail: str) -> bool:
    """Detect LiteLLM/gateway rejections of malformed JSON in function/tool arguments."""
    s = str(detail).lower()
    if re.search(r"unauthorized|forbidden|invalid api key|token_not_found_in_db|(?:http|status code)\s*[: ]\s*40[13]\b", s):
        return False
    if "invalid_function_arguments" in s or re.search(r"(?:function[._ ]arguments|tool(?: call)? arguments).{0,100}(?:valid json|json pars)", s):
        return True
    return "unexpected content after document" in s and any(w in s for w in ("function.arguments", "tool call", "function call", "tool arguments"))


def parse_text_edit_proposal(text: str) -> dict[str, Any]:
    """Parse optional CASE/METHOD/HYPOTHESIS headers plus SEARCH/REPLACE blocks."""
    cleaned = re.sub(r"<think>.*?</think>", "", str(text).replace("\r\n", "\n"), flags=re.S).strip()
    fence = re.fullmatch(r"```[A-Za-z0-9_-]*\n(.*)\n```", cleaned, flags=re.S)
    if fence:
        cleaned = fence.group(1).strip()
    lines = cleaned.split("\n") if cleaned else []
    proposal: dict[str, Any] = {}
    i = 0
    while i < len(lines):
        t = lines[i].strip()
        if not t:
            i += 1
            continue
        if t.startswith("<<<<<<<") and "SEARCH" in t.upper():
            break
        if t.startswith("CASE "):
            proposal["case"] = t[5:].strip()
        elif t.startswith("METHOD "):
            proposal["method"] = t[7:].strip()
        elif t.startswith("HYPOTHESIS "):
            proposal["hypothesis"] = t[11:].strip()
        i += 1
    edits: list[dict[str, str]] = []
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        if lines[i].strip() != "<<<<<<< SEARCH":
            raise ValueError("unexpected content outside SEARCH/REPLACE block")
        mid = lines.index("=======", i + 1)
        end = lines.index(">>>>>>> REPLACE", mid + 1)
        body = lines[i + 1 : mid] + lines[mid + 1 : end]
        if any(ln in ("<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE") for ln in body):
            raise ValueError("nested SEARCH/REPLACE delimiter")
        old = "\n".join(lines[i + 1 : mid])
        new = "\n".join(lines[mid + 1 : end])
        if not old or old == new:
            raise ValueError("empty or no-op SEARCH/REPLACE block")
        edits.append({"old": old, "new": new})
        i = end + 1
    if not edits:
        raise ValueError("no SEARCH/REPLACE blocks found")
    proposal["edits"] = edits
    return proposal


def apply_search_replace_edits(source: str, edits: list[dict[str, str]]) -> str:
    """Apply exact unique SEARCH/REPLACE edits sequentially."""
    out = source
    for idx, edit in enumerate(edits):
        old, new = edit["old"], edit["new"]
        if not old or out.count(old) != 1:
            raise ValueError(f"edit[{idx}] old text must match exactly once")
        out = out.replace(old, new, 1)
    return out


def extract_hotspot_excerpts(sources_by_role: dict[str, str], reads: list[dict[str, Any]] | None = None, max_chars: int = 12000) -> str:
    """Extract compact hotspot windows centered on recent reads or K-loop/kernel landmarks."""
    parts: list[str] = []
    used = 0
    for role, text in sources_by_role.items():
        lines = text.splitlines()
        start = 1
        count = 56
        if reads:
            recent = next((r for r in reversed(reads) if r.get("role") == role and int(r.get("start", 1)) <= len(lines)), None)
            if recent:
                start = max(1, int(recent["start"]))
                count = min(100, int(recent.get("count", 56)))
            else:
                hot = next((n for n, ln in enumerate(lines, 1) if re.search(r"while\s*\(\s*K|for\s*\(\s*int\s+chunk", ln)), 1)
                start = max(1, hot - 10)
        else:
            hot = next((n for n, ln in enumerate(lines, 1) if re.search(r"while\s*\(\s*K|for\s*\(\s*int\s+chunk", ln)), 1)
            start = max(1, hot - 10)
        chunk = "\n".join(lines[start - 1 : start - 1 + count])
        if used + len(chunk) > max_chars:
            chunk = chunk[: max(0, max_chars - used)]
        if chunk:
            parts.append(f"{role} | lines {start}..{start + chunk.count(chr(10))}\n{chunk}")
            used += len(chunk)
        if used >= max_chars:
            break
    return "\n\n".join(parts)


def check_root_anchor_bf16_drift(
    root_bf16_u16: list[int],
    cand_bf16_u16: list[int],
    max_relative_l2: float = 0.003,
    min_cosine: float = 0.9999,
) -> dict[str, Any]:
    """Verify sampled BF16 uint16 outputs stay within drift limits against the original root baseline."""
    if len(root_bf16_u16) != len(cand_bf16_u16) or not root_bf16_u16:
        raise ValueError("sampled BF16 anchor length mismatch")
    a = [struct.unpack("<f", struct.pack("<I", (v & 0xFFFF) << 16))[0] for v in root_bf16_u16]
    b = [struct.unpack("<f", struct.pack("<I", (v & 0xFFFF) << 16))[0] for v in cand_bf16_u16]
    if not all(math.isfinite(x) for x in a) or not all(math.isfinite(x) for x in b):
        return {"relative_l2": 1.0, "cosine": 0.0, "passed": False}
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        rel, cos = (0.0, 1.0) if a == b else (1.0, 0.0)
    else:
        rel = math.sqrt(sum((y - x) * (y - x) for x, y in zip(a, b))) / na
        cos = sum(x * y for x, y in zip(a, b)) / (na * nb)
    return {"relative_l2": rel, "cosine": cos, "passed": rel <= max_relative_l2 and cos >= min_cosine}


def is_eligible_for_gate_retest(
    trial: dict[str, Any],
    min_speedup: float = 1.004,
    case_slowdown_limit: float | None = None,
) -> bool:
    """Return True when relaxing the per-case slowdown cap flips a previously rejected trial to keep."""
    if trial.get("status") != "measured" or "speedup" not in trial or "max_slowdown" not in trial:
        return False

    def _keep(limit: float | None) -> bool:
        return float(trial["speedup"]) >= min_speedup and (limit is None or float(trial["max_slowdown"]) <= limit + 1e-12)

    prev_limit = trial.get("case_slowdown_limit", 0.008)
    return _keep(case_slowdown_limit) and not _keep(prev_limit)


def build_share_bundle(repo_root: Path, out_dir: Path) -> tuple[Path, Path]:
    """Package standalone zero-dependency aka-rsi-share-kit tarball + SHA256."""
    kit_src = repo_root / "examples" / "aka_share_kit"
    stage_root = out_dir / "aka-rsi-share-kit"
    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)

    for fname in ("README.md", "aka_t0_lint.py", "aka_rsi_kit.py"):
        shutil.copy2(kit_src / fname, stage_root / fname)

    cards_dir = stage_root / "karsi_cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    curated_dir = repo_root / "kb" / "curated"
    if curated_dir.is_dir():
        curated_dst = cards_dir / "curated"
        curated_dst.mkdir(parents=True, exist_ok=True)
        for p in sorted(curated_dir.glob("*.json")):
            shutil.copy2(p, curated_dst / p.name)
    for p in sorted((repo_root / "kb").glob("*.md")):
        shutil.copy2(p, cards_dir / p.name)

    wiki_dst = stage_root / "gpu_wiki_clean13"
    export_wiki_dir(curated_dir, wiki_dst)

    sums: list[str] = []
    for p in sorted(stage_root.rglob("*")):
        if p.is_file():
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            rel = p.relative_to(stage_root).as_posix()
            sums.append(f"{digest}  {rel}")
    (stage_root / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")

    tar_path = out_dir / "aka-rsi-share-kit.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(stage_root, arcname="aka-rsi-share-kit")
    tar_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    (out_dir / "aka-rsi-share-kit.tar.gz.sha256").write_text(f"{tar_sha}  {tar_path.name}\n", encoding="utf-8")
    return stage_root, tar_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-dependency RSI helper kit for AKA forks.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-wiki", help="Export kb/curated/*.json to AKA clean-1.3 JSON records.")
    p_exp.add_argument("--kb-dir", required=True, help="Input directory containing kb/curated/*.json.")
    p_exp.add_argument("--out-dir", required=True, help="Output directory for clean-1.3 JSON files.")

    p_q = sub.add_parser("query-kb", help="Query KB with strict arch/wave/signal veto and Q1/Q2 rerank.")
    p_q.add_argument("--kb-dir", required=True, help="Path to KB directory (karsi_cards/ or kb/).")
    p_q.add_argument("--arch", default="", help="Target GPU arch (e.g. gfx1100, sm_80, maca).")
    p_q.add_argument("--stage", default="draft", choices=["draft", "refine"], help="Optimization stage.")
    p_q.add_argument("--signals", default="", help="Comma-separated active signals (e.g. mla_latent_kv,precision_fail).")
    p_q.add_argument("--dominant-bound", default="", help="Active bottleneck tag.")
    p_q.add_argument("--limit", type=int, default=3)
    p_q.add_argument("query", help="Search query.")

    p_b = sub.add_parser("bundle", help="Build standalone dist/aka-rsi-share-kit.tar.gz.")
    p_b.add_argument("--repo-root", default=".", help="Path to kernel-agent-rsi repo root.")
    p_b.add_argument("--out-dir", default="dist", help="Output directory.")

    args = ap.parse_args(argv)
    if args.cmd == "export-wiki":
        written = export_wiki_dir(Path(args.kb_dir), Path(args.out_dir))
        print(json.dumps({"exported": len(written), "out_dir": args.out_dir}, ensure_ascii=False))
        return 0
    if args.cmd == "query-kb":
        sigs = [s.strip() for s in args.signals.split(",") if s.strip()]
        hits = query_kb(
            Path(args.kb_dir),
            args.query,
            arch=args.arch,
            stage=args.stage,
            signals=sigs,
            dominant_bound=args.dominant_bound,
            limit=args.limit,
        )
        print(json.dumps({"count": len(hits), "hits": hits}, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "bundle":
        stage_root, tar_path = build_share_bundle(Path(args.repo_root), Path(args.out_dir))
        print(json.dumps({"stage_dir": str(stage_root), "tarball": str(tar_path)}, ensure_ascii=False))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
