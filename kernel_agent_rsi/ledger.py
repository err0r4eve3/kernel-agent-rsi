"""Append-only experiment ledger linter, mechanism dedup index, and freeze helper.

Standard 11-column TSV schema (``EXPERIMENTS.tsv``):
  id, timestamp, parent, target_cases, mechanism_family, hypothesis,
  exact_change, correctness, local_result, decision, notes
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

COLUMNS = (
    "id",
    "timestamp",
    "parent",
    "target_cases",
    "mechanism_family",
    "hypothesis",
    "exact_change",
    "correctness",
    "local_result",
    "decision",
    "notes",
)

CLOSED_TOKENS = (
    "REGRESSION",
    "CLOSED",
    "NO_GAIN",
    "REFUTED",
    "PARKED",
    "INCORRECT",
    "ABANDONED",
    "REJECTED",
)

DEFAULT_FAMILIES: dict[str, tuple[str, ...]] = {
    "register-direct": ("register-direct", "register direct", "direct fragment", "bypass smem"),
    "load-width": ("vec4", "128bit", "wide load", "packet width", "vectorized"),
    "branchless-guard": ("branchless", "clamp", "guard removal", "predicate"),
    "softmax-restructure": ("max-free", "maxfree", "reduce_max", "online softmax", "exp2"),
    "output-path": ("direct output", "epilogue", "stg128", "store coalesce"),
    "tile-granularity": ("tokens per cta", "pair", "quad", "wave tile", "cta size"),
    "occupancy-regs": ("occupancy", "maxreg", "register cap", "residency", "min_blocks"),
    "cold-scheduling": ("page loop", "prefetch", "touch page", "cold", "swizzle"),
}


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_ledger(path: str | Path) -> list[dict[str, str]]:
    ledger_path = Path(path)
    with ledger_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        return [row for row in reader if (row.get("id") or "").strip()]


def lint_ledger(
    path: str | Path,
    *,
    only_ids: set[str] | None = None,
    max_decision_len: int = 40,
    max_correctness_len: int = 64,
) -> dict[str, Any]:
    """Validate TSV width, duplicate IDs, required fields, and short-column overflow."""
    ledger_path = Path(path)
    issues: list[str] = []
    seen_ids: set[str] = set()
    checked = 0

    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return {"checked": 0, "issues": ["ledger is empty"], "passed": False}

    header = lines[0].split("\t")
    if tuple(header) != COLUMNS:
        issues.append(f"line 1: expected columns {list(COLUMNS)}, got {header}")

    for lineno, line in enumerate(lines[1:], 2):
        if not line.strip():
            continue
        fields = line.split("\t")
        row_id = fields[0].strip() if fields else ""
        if only_ids is not None and row_id not in only_ids:
            continue
        checked += 1
        if len(fields) != len(COLUMNS):
            issues.append(f"line {lineno} ({row_id or '<empty>'}): expected {len(COLUMNS)} columns, got {len(fields)}")
            continue
        if not row_id:
            issues.append(f"line {lineno}: missing id")
        elif row_id in seen_ids:
            issues.append(f"line {lineno} ({row_id}): duplicate experiment id")
        else:
            seen_ids.add(row_id)

        row = dict(zip(COLUMNS, fields))
        for req in ("id", "parent", "target_cases", "hypothesis", "decision"):
            if not row[req].strip():
                issues.append(f"line {lineno} ({row_id}): missing required field {req!r}")
        if len(row["decision"]) > max_decision_len:
            issues.append(
                f"line {lineno} ({row_id}): 'decision' has {len(row['decision'])} chars (> {max_decision_len}); "
                "check for column shift and move prose to 'notes'"
            )
        if len(row["correctness"]) > max_correctness_len:
            issues.append(
                f"line {lineno} ({row_id}): 'correctness' has {len(row['correctness'])} chars (> {max_correctness_len}); "
                "check for column shift and move prose to 'notes'"
            )

    return {"checked": checked, "issues": issues, "passed": len(issues) == 0}


def _mentions_case(text: str, case: int) -> bool:
    return bool(re.search(rf"(?<![a-z0-9])c{case}(?![0-9])|\bcase\s*{case}(?![0-9])", text, re.IGNORECASE))


class ClosedIndex:
    """Read-only search and coverage matrix over ``EXPERIMENTS.tsv``."""

    def __init__(self, rows: list[dict[str, str]], families: dict[str, tuple[str, ...]] | None = None) -> None:
        self.rows = rows
        self.families = families or DEFAULT_FAMILIES

    @classmethod
    def from_tsv(cls, path: str | Path, families: dict[str, tuple[str, ...]] | None = None) -> ClosedIndex:
        return cls(load_ledger(path), families=families)

    @staticmethod
    def _haystack(row: dict[str, str]) -> str:
        parts = [row.get(k) or "" for k in ("target_cases", "mechanism_family", "hypothesis", "exact_change", "notes")]
        return " ".join(parts).lower()

    @staticmethod
    def _is_closed(row: dict[str, str]) -> bool:
        decision = (row.get("decision") or "").upper()
        return any(tok in decision for tok in CLOSED_TOKENS)

    def search(
        self,
        *,
        cases: list[int] | None = None,
        keywords: list[str] | None = None,
        closed_only: bool = False,
    ) -> list[dict[str, str]]:
        selected = self.rows
        for case in cases or ():
            selected = [r for r in selected if _mentions_case(self._haystack(r), case)]
        if keywords:
            lowered = [k.lower() for k in keywords]
            selected = [r for r in selected if any(k in self._haystack(r) for k in lowered)]
        if closed_only:
            selected = [r for r in selected if self._is_closed(r)]
        return selected

    def family_matrix(self, cases: list[int]) -> dict[str, dict[int, tuple[int, int]]]:
        """Return ``{family: {case: (closed_count, total_count)}}``."""
        matrix: dict[str, dict[int, tuple[int, int]]] = {}
        for family, keys in self.families.items():
            row_map: dict[int, tuple[int, int]] = {}
            for case in cases:
                fam_key = family.lower()
                hits = [
                    r for r in self.rows
                    if _mentions_case(self._haystack(r), case)
                    and (
                        fam_key in self._haystack(r)
                        or any(k.lower() in self._haystack(r) for k in keys)
                    )
                ]
                closed = sum(1 for r in hits if self._is_closed(r))
                row_map[case] = (closed, len(hits))
            matrix[family] = row_map
        return matrix

    def render_family_matrix(self, cases: list[int]) -> str:
        matrix = self.family_matrix(cases)
        lines = [f"{'family':<22}" + "".join(f"c{c:<7}" for c in cases)]
        for family, row_map in matrix.items():
            cells = []
            for case in cases:
                closed, total = row_map[case]
                cells.append(f"{closed}/{total}" if total else "-")
            lines.append(f"{family:<22}" + "".join(f"{cell:<8}" for cell in cells))
        lines.append("")
        lines.append("cells show closed/total ledger rows; '-' means untried on that case")
        return "\n".join(lines)


def freeze_delivery(
    candidate_path: str | Path,
    artifacts: list[str | Path],
    output_dir: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``FREEZE.json`` and ``SHA256SUMS`` binding source and verification artifacts."""
    cand = Path(candidate_path).resolve()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not cand.is_file():
        raise FileNotFoundError(f"candidate file not found: {cand}")

    entries: list[dict[str, str]] = []
    sum_lines: list[str] = []
    seen_paths: set[Path] = set()
    for item in [cand, *(Path(a).resolve() for a in artifacts)]:
        if item in seen_paths:
            continue
        if not item.is_file():
            raise FileNotFoundError(f"artifact file not found: {item}")
        seen_paths.add(item)
        digest = sha256_file(item)
        entries.append({"name": item.name, "sha256": digest})
        sum_lines.append(f"{digest}  {item.name}")

    freeze = {
        "schema": "kernel-agent-rsi-freeze/v1",
        "candidate": {"name": cand.name, "sha256": sha256_file(cand)},
        "artifacts": entries,
        "metadata": metadata or {},
    }
    (out / "FREEZE.json").write_text(json.dumps(freeze, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "SHA256SUMS").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")
    return freeze
