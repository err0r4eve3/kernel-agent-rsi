"""Mutation-hardened correctness oracle, holdout reservation, and byte-floor gate.

Defends against four failure modes that routinely bypass naive tolerance checks:
1. Low-scale / uniform inputs where wrong kernels (e.g. ignoring Q or K) stay
   within atol=1e-2.
2. Unwritten or partially written output buffers (defeated via NaN poisoning).
3. Cross-call caching across fixed buffer addresses (defeated via same-address
   payload rewrites and algebraic probes such as V-negation linearity).
4. Impossible speedups caused by skipped memory reads (flagged against the
   physical byte-floor lower bound).
"""
from __future__ import annotations

import hashlib
import json
import math
import secrets
from pathlib import Path
from typing import Any, Callable

HOLDOUT_SCHEMA = "kernel-agent-rsi-holdout/v1"


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_holdout_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Validate schema, seed disjointness, SHA-256 bindings, and tolerances."""
    if plan.get("schema") != HOLDOUT_SCHEMA:
        raise ValueError(f"expected schema {HOLDOUT_SCHEMA!r}")
    dev = plan.get("development_seeds")
    hold = plan.get("holdout_seeds")
    for label, seeds in (("development_seeds", dev), ("holdout_seeds", hold)):
        if (
            not isinstance(seeds, list)
            or not seeds
            or any(type(s) is not int or not 0 <= s < 2**31 for s in seeds)
            or len(seeds) != len(set(seeds))
        ):
            raise ValueError(f"{label} must be nonempty unique 31-bit integers")
    if set(dev) & set(hold):
        raise ValueError("holdout_seeds overlap development_seeds")
    if len(hold) < 2:
        raise ValueError("holdout_seeds requires at least 2 seeds for same-address payload rewrites")
    cases = plan.get("cases")
    if not isinstance(cases, list) or not cases or len(cases) != len(set(cases)):
        raise ValueError("cases must be a nonempty unique list")
    for key in ("candidate_sha256", "config_sha256"):
        if not _is_hex64(plan.get(key)):
            raise ValueError(f"missing or invalid frozen {key}")
    for tol in ("rtol", "atol"):
        val = plan.get(tol)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or val <= 0:
            raise ValueError(f"invalid {tol}: {val!r}")
    return plan


def reserve_holdout(
    candidate_path: str | Path,
    config_path: str | Path,
    cases: list[Any],
    development_seeds: list[int],
    *,
    n_holdout: int = 2,
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> dict[str, Any]:
    """Reserve source-bound disjoint random seeds for confirmation checks."""
    if n_holdout < 2:
        raise ValueError("n_holdout must be >= 2")
    hold: list[int] = []
    used = set(development_seeds)
    while len(hold) < n_holdout:
        seed = secrets.randbelow(2**31)
        if seed not in used:
            hold.append(seed)
            used.add(seed)
    plan = {
        "schema": HOLDOUT_SCHEMA,
        "candidate_sha256": sha256_file(candidate_path),
        "config_sha256": sha256_file(config_path),
        "cases": list(cases),
        "development_seeds": list(development_seeds),
        "holdout_seeds": hold,
        "atol": atol,
        "rtol": rtol,
    }
    return validate_holdout_plan(plan)


def exercise_same_address(
    invoke: Callable[[list[Any]], Any],
    oracle: Callable[[list[Any]], Any],
    fixtures: list[list[Any]],
    ops: dict[str, Callable[..., Any]],
    *,
    input_count: int = 4,
    output_index: int = 4,
    algebraic_probe: Callable[[list[Any], Any, dict[str, Callable[..., Any]]], tuple[str, Any] | None] | None = None,
) -> list[dict[str, Any]]:
    """Run fixtures through fixed buffer addresses with NaN poison and input guards.

    ``ops`` must provide: ``clone``, ``copy``, ``poison``, ``identity``,
    ``exact``, ``synchronize``, ``equal``.
    """
    if not fixtures:
        raise ValueError("fixtures must be nonempty")
    mutable_end = max(input_count, output_index + 1)
    args = [ops["clone"](x) for x in fixtures[0][:mutable_end]] + list(fixtures[0][mutable_end:])
    identities = [ops["identity"](x) for x in args[:mutable_end]]
    checks: list[dict[str, Any]] = []

    for i, fixture in enumerate(fixtures):
        for dst, src in zip(args[:input_count], fixture[:input_count]):
            ops["copy"](dst, src)
        # Refresh non-mutable trailing parameters so each fixture carries its own scalars/flags.
        if len(fixture) > mutable_end:
            args[mutable_end:] = list(fixture[mutable_end:])
        reference = oracle(args)

        base_inputs = [ops["clone"](x) for x in args[:input_count]]
        phases: list[tuple[str, Callable[[], None] | None, Any]] = [("fresh", None, reference)]
        if algebraic_probe is not None:
            probe = algebraic_probe(args, reference, ops)
            if probe is not None:
                if len(probe) == 3:
                    phase_name, mutate_fn, expected = probe
                    phases.append((phase_name, mutate_fn, expected))
                else:
                    phase_name, expected = probe
                    phases.append((phase_name, None, expected))

        for phase_name, mutate_fn, expected in phases:
            for dst, src in zip(args[:input_count], base_inputs):
                ops["copy"](dst, src)
            if mutate_fn is not None:
                mutate_fn()
            frozen = [ops["clone"](x) for x in args[:input_count]]
            ops["poison"](args[output_index])
            returned = invoke(args)
            ops["synchronize"]()
            inputs_unchanged = all(ops["exact"](a, b) for a, b in zip(frozen, args[:input_count]))
            same_addresses = identities == [ops["identity"](x) for x in args[:mutable_end]]
            output_ok = bool(ops["equal"](args[output_index], expected))
            same_obj = returned is args[output_index]
            passed = bool(same_obj and output_ok and inputs_unchanged and same_addresses)
            checks.append({
                "fixture": i,
                "phase": phase_name,
                "passed": passed,
                "returned_same_output": same_obj,
                "output_ok": output_ok,
                "inputs_unchanged": inputs_unchanged,
                "same_addresses": same_addresses,
            })
            # Restore base inputs so one bad kernel cannot taint the next phase.
            for dst, src in zip(args[:input_count], base_inputs):
                ops["copy"](dst, src)
    return checks


def run_mutant_audit(
    oracle: Callable[[list[Any]], Any],
    fixtures: list[list[Any]],
    ops: dict[str, Callable[..., Any]],
    *,
    mutants: dict[str, Callable[[list[Any]], Any]] | None = None,
    input_count: int = 4,
    output_index: int = 4,
    algebraic_probe: Callable[[list[Any], Any, dict[str, Callable[..., Any]]], tuple[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Audit the oracle itself by ensuring reference passes and all mutants fail.

    Built-in mutants test zero output, partial write, cross-call cache, and
    input mutation. Callers may pass domain-specific mutants (e.g. ignore Q/K).
    Requires at least 2 fixtures or an ``algebraic_probe`` so cross-call
    caching is actually exercisable.
    """
    if len(fixtures) < 2 and algebraic_probe is None:
        raise ValueError("run_mutant_audit requires >= 2 fixtures or an algebraic_probe to catch cross_call_cache")
    def good(args: list[Any]) -> Any:
        ops["copy"](args[output_index], oracle(args))
        return args[output_index]

    def zero(args: list[Any]) -> Any:
        ops["zero"](args[output_index])
        return args[output_index]

    def partial_write(args: list[Any]) -> Any:
        ops["partial_copy"](args[output_index], oracle(args))
        return args[output_index]

    cached: list[Any] = []

    def cross_call_cache(args: list[Any]) -> Any:
        if not cached:
            cached.append(ops["clone"](oracle(args)))
        ops["copy"](args[output_index], cached[0])
        return args[output_index]

    def mutate_input(args: list[Any]) -> Any:
        ops["copy"](args[output_index], oracle(args))
        ops["mutate"](args[0])
        return args[output_index]

    suite: dict[str, Callable[[list[Any]], Any]] = {
        "zero_output": zero,
        "partial_write": partial_write,
        "cross_call_cache": cross_call_cache,
        "mutate_input": mutate_input,
    }
    if mutants:
        suite.update(mutants)

    ref_checks = exercise_same_address(
        good,
        oracle,
        fixtures,
        ops,
        input_count=input_count,
        output_index=output_index,
        algebraic_probe=algebraic_probe,
    )
    ref_passed = all(c["passed"] for c in ref_checks)

    mutant_results: dict[str, dict[str, Any]] = {}
    for name, fn in suite.items():
        checks = exercise_same_address(
            fn,
            oracle,
            fixtures,
            ops,
            input_count=input_count,
            output_index=output_index,
            algebraic_probe=algebraic_probe,
        )
        caught = not all(c["passed"] for c in checks)
        mutant_results[name] = {
            "caught": caught,
            "failed_checks": sum(1 for c in checks if not c["passed"]),
            "total_checks": len(checks),
        }

    killed = sum(1 for r in mutant_results.values() if r["caught"])
    total = len(mutant_results)
    return {
        "reference_passed": ref_passed,
        "mutants": mutant_results,
        "killed": killed,
        "total": total,
        "passed": ref_passed and (killed == total),
    }


def byte_floor_check(
    measured_us: float,
    required_bytes: int | float,
    copy_bandwidth_gbps: float,
    launch_floor_us: float,
    *,
    tolerance: float = 0.05,
) -> dict[str, Any]:
    """Compare measured runtime against the physical launch + byte-transfer floor.

    Unit conversion: ``bytes / (GB/s * 1e9) * 1e6 == bytes / (GB/s * 1e3)`` us.
    A kernel faster than ``floor_us * (1 - tolerance)`` is flagged as
    ``SUSPICIOUS_TOO_FAST`` so skipped memory reads are investigated immediately.
    """
    if not math.isfinite(measured_us) or measured_us <= 0:
        raise ValueError(f"measured_us must be finite and positive, got {measured_us!r}")
    if required_bytes < 0:
        raise ValueError(f"required_bytes must be >= 0, got {required_bytes!r}")
    if not math.isfinite(copy_bandwidth_gbps) or copy_bandwidth_gbps <= 0:
        raise ValueError(f"copy_bandwidth_gbps must be finite and positive, got {copy_bandwidth_gbps!r}")
    if not math.isfinite(launch_floor_us) or launch_floor_us < 0:
        raise ValueError(f"launch_floor_us must be finite and >= 0, got {launch_floor_us!r}")
    if not 0.0 <= tolerance < 1.0:
        raise ValueError(f"tolerance must be in [0, 1), got {tolerance!r}")

    transfer_us = float(required_bytes) / (float(copy_bandwidth_gbps) * 1e3)
    floor_us = max(float(launch_floor_us), float(launch_floor_us) + transfer_us)
    threshold_us = floor_us * (1.0 - tolerance)
    suspicious = measured_us < threshold_us
    return {
        "status": "SUSPICIOUS_TOO_FAST" if suspicious else "OK",
        "measured_us": float(measured_us),
        "transfer_us": transfer_us,
        "launch_floor_us": float(launch_floor_us),
        "floor_us": floor_us,
        "threshold_us": threshold_us,
        "ratio_to_floor": measured_us / floor_us if floor_us > 0 else float("inf"),
        "suspicious": suspicious,
    }


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
