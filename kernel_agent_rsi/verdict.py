"""Seven-state paired-difference verdict engine for kernel benchmarks.

Verdicts strictly distinguish genuine latency gains from regressions, noise,
order-dependent drift, correctness failures, control-only checks, and invalid
measurement setups:

  GAIN               Paired mean reduction exceeds empirical noise margin.
  REGRESSION         Paired mean slowdown exceeds empirical noise margin.
  INCONCLUSIVE       Insufficient pairs or difference sits inside noise margin.
  NOISY              Balanced order halves or repeated runs disagree significantly.
  CONTROL_ONLY       Same-source A/A within margin or explicitly unchanged case.
  INCORRECT          Correctness check failed.
  CHECK_MEASUREMENT  Cold flush, GPU load, native identity, or A/A check failed.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .gpu_monitor import validate_environment_protocol

COLD_SCHEMA = "kernel-agent-rsi-cold/v1"
DEFAULT_COLD_FLUSH_BYTES = 256 << 20
DEFAULT_FLOOR_PCT = 0.5
DEFAULT_SIGMA_MULT = 3.0
DEFAULT_MIN_PAIRS = 3


class Verdict(str, Enum):
    GAIN = "GAIN"
    REGRESSION = "REGRESSION"
    INCONCLUSIVE = "INCONCLUSIVE"
    NOISY = "NOISY"
    CONTROL_ONLY = "CONTROL_ONLY"
    INCORRECT = "INCORRECT"
    CHECK_MEASUREMENT = "CHECK_MEASUREMENT"


@dataclass(frozen=True)
class VerdictResult:
    case: Any
    verdict: Verdict
    mean_reduction_pct: float | None
    margin_pct: float | None
    n_pairs: int
    control_us: float | None
    candidate_us: float | None
    reasons: tuple[str, ...]
    pair_reductions_pct: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "case": self.case,
            "verdict": self.verdict.value,
            "mean_reduction_pct": self.mean_reduction_pct,
            "margin_pct": self.margin_pct,
            "n_pairs": self.n_pairs,
            "control_us": self.control_us,
            "candidate_us": self.candidate_us,
            "reasons": list(self.reasons),
            "pair_reductions_pct": list(self.pair_reductions_pct),
        }


def compute_pair_reductions(pairs_us: list[list[float]] | list[tuple[float, float]]) -> list[float]:
    """Compute per-pair latency reduction ``100 * (1 - candidate / control)``."""
    reductions: list[float] = []
    for pair in pairs_us:
        if len(pair) != 2:
            raise ValueError(f"each timing pair must have 2 values, got {pair!r}")
        ctrl, cand = float(pair[0]), float(pair[1])
        if not (math.isfinite(ctrl) and math.isfinite(cand)) or ctrl <= 0 or cand <= 0:
            raise ValueError(f"timing values must be finite and positive, got {pair!r}")
        reductions.append(100.0 * (1.0 - cand / ctrl))
    return reductions


def compute_margin(
    reductions: list[float],
    floor_pct: float = DEFAULT_FLOOR_PCT,
    sigma_mult: float = DEFAULT_SIGMA_MULT,
) -> float:
    """Empirical paired-difference noise margin: ``max(floor_pct, k * sd / sqrt(n))``."""
    n = len(reductions)
    if n < 2:
        return floor_pct
    sd = statistics.stdev(reductions)
    return max(floor_pct, sigma_mult * sd / math.sqrt(n))


def validate_cold_protocol(protocol: Any, expected_flush_bytes: int | None = None) -> tuple[bool, str]:
    """Verify that every timed sample was preceded by a completed L2 cold flush."""
    if not isinstance(protocol, dict) or protocol.get("schema") != COLD_SCHEMA:
        return False, f"missing or invalid cold protocol schema (expected {COLD_SCHEMA})"
    samples = protocol.get("samples")
    flushes = protocol.get("pre_call_flushes")
    flush_bytes = protocol.get("flush_bytes")
    aggregation = protocol.get("aggregation")
    if type(samples) is not int or samples < 2:
        return False, f"cold timing requires samples >= 2, got {samples!r}"
    if type(flushes) is not int or flushes != samples:
        return False, f"cold flush count mismatch: pre_call_flushes={flushes!r} != samples={samples!r}"
    if type(flush_bytes) is not int or flush_bytes <= 0:
        return False, f"cold flush_bytes must be positive integer, got {flush_bytes!r}"
    if expected_flush_bytes is not None and flush_bytes != expected_flush_bytes:
        return False, f"cold flush_bytes={flush_bytes} != expected {expected_flush_bytes}"
    if aggregation != "median":
        return False, f"cold aggregation must be 'median', got {aggregation!r}"
    return True, ""


def _check_native_identity(row: dict[str, Any], allow_identical_cases: set[Any]) -> list[str]:
    issues: list[str] = []
    case = row.get("case")
    ctrl_sha = row.get("control_source_sha256")
    cand_sha = row.get("candidate_source_sha256")
    ctrl_cache = row.get("control_cache_dir")
    cand_cache = row.get("candidate_cache_dir")

    if ctrl_sha and cand_sha and ctrl_sha != cand_sha:
        if ctrl_cache is not None and cand_cache is not None and ctrl_cache == cand_cache:
            issues.append("distinct sources shared the same compilation cache directory")

    if row.get("native_changed_between_preflight_and_timing"):
        issues.append("native binary signature changed between preflight and timing")

    if row.get("native_preflight_passed") is False:
        issues.append("native preflight failed")

    ctrl_sig = row.get("control_native_signature")
    cand_sig = row.get("candidate_native_signature")
    unchanged = bool(row.get("unchanged_control_case", False)) or (case in allow_identical_cases)
    is_aa = bool(ctrl_sha and cand_sha and ctrl_sha == cand_sha)
    if ctrl_sig is not None and cand_sig is not None and ctrl_sig == cand_sig:
        if not unchanged and not is_aa:
            issues.append("control and candidate native signatures are identical; route may not be hit")
    return issues


def _has_opposing_order_halves(reductions: list[float], floor_pct: float) -> bool:
    """Detect order-dependent sign reversal between the first and second halves of pairs."""
    if len(reductions) < 4:
        return False
    mid = len(reductions) // 2
    first = statistics.mean(reductions[:mid])
    second = statistics.mean(reductions[mid:])
    return (first > floor_pct and second < -floor_pct) or (first < -floor_pct and second > floor_pct)


def _has_opposing_prior_runs(row: dict[str, Any], mean_reduction: float, margin: float) -> bool:
    prior = row.get("prior_run_verdicts") or []
    if abs(mean_reduction) <= margin:
        return False
    current_sign = 1 if mean_reduction > 0 else -1
    for prev in prior:
        if prev == Verdict.GAIN.value and current_sign < 0:
            return True
        if prev == Verdict.REGRESSION.value and current_sign > 0:
            return True
    return False


def evaluate_case(
    row: dict[str, Any],
    *,
    floor_pct: float = DEFAULT_FLOOR_PCT,
    sigma_mult: float = DEFAULT_SIGMA_MULT,
    min_pairs: int = DEFAULT_MIN_PAIRS,
    expected_flush_bytes: int | None = None,
    allow_identical_cases: set[Any] | None = None,
) -> VerdictResult:
    """Evaluate a single paired-benchmark result row into one of 7 strict verdicts."""
    allow = allow_identical_cases or set()
    case = row.get("case")
    pairs_raw = row.get("pairs_us") or []

    # Parse timing stats early so even CHECK_MEASUREMENT / INCORRECT keep raw numbers.
    ctrl_us: float | None = None
    cand_us: float | None = None
    reductions: list[float] = []
    mean_red: float | None = None
    margin: float | None = None
    timing_error: str | None = None
    if pairs_raw:
        try:
            reductions = compute_pair_reductions(pairs_raw)
            ctrl_us = statistics.median(float(p[0]) for p in pairs_raw)
            cand_us = statistics.median(float(p[1]) for p in pairs_raw)
            mean_red = statistics.mean(reductions)
            margin = compute_margin(reductions, floor_pct=floor_pct, sigma_mult=sigma_mult)
        except ValueError as exc:
            timing_error = str(exc)

    def _emit(verdict: Verdict, reasons: list[str]) -> VerdictResult:
        return VerdictResult(
            case=case,
            verdict=verdict,
            mean_reduction_pct=mean_red,
            margin_pct=margin,
            n_pairs=len(reductions),
            control_us=ctrl_us,
            candidate_us=cand_us,
            reasons=tuple(reasons),
            pair_reductions_pct=tuple(reductions),
        )

    measurement_issues: list[str] = []
    if timing_error:
        measurement_issues.append(timing_error)

    # 1. Cold-flush protocol check.
    expected_count = len(pairs_raw)
    if row.get("timing_mode") == "cold":
        cold_map = row.get("cold_protocols")
        if not isinstance(cold_map, dict):
            measurement_issues.append("timing_mode='cold' requires per-process cold_protocols")
        else:
            for side in ("control", "candidate"):
                protos = cold_map.get(side)
                if not isinstance(protos, list) or not protos:
                    measurement_issues.append(f"missing cold_protocols for {side}")
                else:
                    if expected_count and len(protos) != expected_count:
                        measurement_issues.append(
                            f"{side} cold_protocols count {len(protos)} != pair count {expected_count}"
                        )
                    for idx, proto in enumerate(protos):
                        ok, reason = validate_cold_protocol(proto, expected_flush_bytes=expected_flush_bytes)
                        if not ok:
                            measurement_issues.append(f"{side} cold_protocol[{idx}]: {reason}")

    # 2. Per-process external GPU utilization guard.
    env_map = row.get("environment_protocols")
    if not isinstance(env_map, dict):
        measurement_issues.append("missing per-process environment_protocols")
    else:
        for side in ("control", "candidate"):
            protos = env_map.get(side)
            if not isinstance(protos, list) or not protos:
                measurement_issues.append(f"missing environment_protocols for {side}")
            else:
                if expected_count and len(protos) != expected_count:
                    measurement_issues.append(
                        f"{side} environment_protocols count {len(protos)} != pair count {expected_count}"
                    )
                for idx, proto in enumerate(protos):
                    ok, reason = validate_environment_protocol(proto)
                    if not ok:
                        measurement_issues.append(f"{side} env[{idx}]: {reason}")

    # 3. Source, cache, and native identity checks.
    measurement_issues.extend(_check_native_identity(row, allow))

    if measurement_issues or mean_red is None or margin is None:
        if not measurement_issues:
            measurement_issues.append("no valid timing pairs present")
        return _emit(Verdict.CHECK_MEASUREMENT, measurement_issues)

    # 4. Same-source A/A sanity check.
    ctrl_sha = row.get("control_source_sha256")
    cand_sha = row.get("candidate_source_sha256")
    is_aa = bool(ctrl_sha and cand_sha and ctrl_sha == cand_sha)
    if is_aa:
        if abs(mean_red) > margin:
            return _emit(
                Verdict.CHECK_MEASUREMENT,
                [f"same-source A/A drift {mean_red:+.2f}% exceeds margin ±{margin:.2f}%"],
            )
        if row.get("correct") is False:
            return _emit(Verdict.INCORRECT, ["correctness check failed on same-source A/A"])
        return _emit(Verdict.CONTROL_ONLY, ["same-source A/A check within noise margin"])

    # 5. Correctness gate.
    if row.get("correct") is not True:
        return _emit(Verdict.INCORRECT, ["correctness check failed or missing"])

    # 6. Explicitly unchanged control case.
    if row.get("unchanged_control_case") or (case in allow):
        return _emit(Verdict.CONTROL_ONLY, ["case declared as unchanged control path"])

    # 7. Order / cross-run sign conflict -> NOISY.
    if _has_opposing_order_halves(reductions, floor_pct):
        return _emit(Verdict.NOISY, ["first and second halves of balanced schedule have opposing signs"])
    if _has_opposing_prior_runs(row, mean_red, margin):
        return _emit(Verdict.NOISY, ["current valid run opposes prior valid run verdict"])

    # 8. Sample-count and noise-margin check.
    if len(reductions) < min_pairs:
        return _emit(
            Verdict.INCONCLUSIVE,
            [f"only {len(reductions)} pairs (< min_pairs={min_pairs}); collect more pairs"],
        )
    if abs(mean_red) <= margin:
        return _emit(
            Verdict.INCONCLUSIVE,
            [f"mean reduction {mean_red:+.2f}% sits within margin ±{margin:.2f}%"],
        )

    # 9. Confirmed GAIN or REGRESSION.
    if mean_red > margin:
        return _emit(Verdict.GAIN, [f"mean reduction {mean_red:+.2f}% exceeds margin ±{margin:.2f}%"])
    return _emit(Verdict.REGRESSION, [f"mean regression {mean_red:+.2f}% exceeds margin ±{margin:.2f}%"])


def evaluate_results(rows: list[dict[str, Any]], **kwargs: Any) -> list[VerdictResult]:
    """Evaluate a list of paired-benchmark rows."""
    return [evaluate_case(row, **kwargs) for row in rows]


def exit_code_for_verdicts(results: list[VerdictResult]) -> int:
    """Return 2 on INCORRECT or CHECK_MEASUREMENT, 0 otherwise."""
    bad = {Verdict.INCORRECT, Verdict.CHECK_MEASUREMENT}
    return 2 if any(r.verdict in bad for r in results) else 0


def render_verdict_markdown(results: list[VerdictResult], title: str = "VERDICT") -> str:
    """Render a compact Markdown summary suitable for low-token agent reads."""
    lines = [
        f"# {title}",
        "",
        "| Case | Verdict | Control (us) | Candidate (us) | Reduction | Margin | Pairs | Reason |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        ctrl = f"{r.control_us:.3f}" if r.control_us is not None else "—"
        cand = f"{r.candidate_us:.3f}" if r.candidate_us is not None else "—"
        red = f"{r.mean_reduction_pct:+.2f}%" if r.mean_reduction_pct is not None else "—"
        mrg = f"±{r.margin_pct:.2f}%" if r.margin_pct is not None else "—"
        reason = "; ".join(r.reasons).replace("|", "\\|")
        lines.append(f"| {r.case} | `{r.verdict.value}` | {ctrl} | {cand} | {red} | {mrg} | {r.n_pairs} | {reason} |")
    lines.append("")
    counts: dict[str, int] = {}
    for r in results:
        counts[r.verdict.value] = counts.get(r.verdict.value, 0) + 1
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    lines.append(f"Summary: {summary or 'none'}")
    return "\n".join(lines) + "\n"
