#!/usr/bin/env python3
"""Runnable zero-GPU walkthrough of kernel-agent-rsi.

Demonstrates:
1. The Scale-0.125 Trap (naive atol=1e-2 misses broken mutants).
2. The Hardened Oracle (multi-scale + NaN poison + same-address + V-negation
   linearity -> catches 7/7 mutants, 100% kill rate).
3. Process-isolated ABBA/BAAB paired benchmark + 7-state VERDICT.md.
4. Byte-floor sanity check, AST preflight, ledger lint, and closed-index matrix.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.sparse_attention_demo.sparse_attn import (  # noqa: E402
    make_inputs,
    make_list_ops,
    max_abs_error,
    mutant_ignore_k,
    mutant_ignore_q,
    mutant_mean_v,
    reference_attention,
    v_negation_probe,
)
from kernel_agent_rsi.ledger import ClosedIndex, lint_ledger  # noqa: E402
from kernel_agent_rsi.oracle import byte_floor_check, run_mutant_audit  # noqa: E402
from kernel_agent_rsi.paired import run_paired_benchmark  # noqa: E402
from kernel_agent_rsi.preflight import PreflightPolicy, inspect_source  # noqa: E402
from kernel_agent_rsi.pruning import (  # noqa: E402
    BettingEProcessMonitor,
    CandidateStep,
    ConformalRiskCalibrator,
    EliteArchiveContext,
    ShapeEarlyStopper,
    calibrate_shape_stopper,
)
from kernel_agent_rsi.routing import fit_router  # noqa: E402
from kernel_agent_rsi.verdict import evaluate_case  # noqa: E402


def demo_scale_trap_and_oracle() -> None:
    print("=== 1. Scale-0.125 Trap (naive atol=1e-2) ===")
    ops = make_list_ops(atol=1e-2, rtol=1e-2)
    low_scale = make_inputs(num_tokens=8, dim=8, num_blocks=4, input_scale=0.125, seed=11)
    ref_low = reference_attention(low_scale)

    mutants = {
        "ignore_q": mutant_ignore_q,
        "ignore_k": mutant_ignore_k,
        "mean_v": mutant_mean_v,
    }
    for name, fn in mutants.items():
        args = [ops["clone"](x) for x in low_scale]
        out = fn(args)
        err = max_abs_error(out, ref_low)
        status = "BYPASSED" if err <= 1e-2 else "CAUGHT"
        print(f"  {name:<10} scale=0.125 max_abs={err:.6f} -> {status}")

    print("\n=== 2. Hardened Oracle (scale=1.0 + NaN poison + V-negation + mutant audit) ===")
    high_fixtures = [
        make_inputs(num_tokens=8, dim=8, num_blocks=4, input_scale=1.0, seed=101),
        make_inputs(num_tokens=8, dim=8, num_blocks=4, input_scale=1.0, seed=202),
    ]
    # Add a cached-output mutant on top of the 3 domain mutants + built-in mutants.
    audit = run_mutant_audit(
        reference_attention,
        high_fixtures,
        ops,
        mutants=mutants,
        algebraic_probe=v_negation_probe,
    )
    print(f"  reference_passed={audit['reference_passed']}  killed={audit['killed']}/{audit['total']}")
    for name, info in audit["mutants"].items():
        print(f"  - {name:<18} caught={info['caught']} ({info['failed_checks']}/{info['total_checks']} checks failed)")
    if not audit["passed"]:
        raise RuntimeError("hardened oracle failed mutant audit")


def demo_paired_and_verdicts() -> None:
    print("\n=== 3. Process-Isolated ABBA/BAAB Paired Benchmark ===")
    adapter = ROOT / "examples" / "sparse_attention_demo" / "synthetic_adapter.py"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ctrl = tmp_path / "control.json"
        cand = tmp_path / "candidate.json"
        ctrl.write_text(json.dumps({"latency_us": 50.0, "jitter_pct": 0.4, "correct": True}), encoding="utf-8")
        cand.write_text(json.dumps({"latency_us": 46.5, "jitter_pct": 0.4, "correct": True}), encoding="utf-8")

        res = run_paired_benchmark(
            adapter_path=adapter,
            control_path=ctrl,
            candidate_path=cand,
            cases=[6],
            output_dir=tmp_path / "out_gain",
            procs=4,
            samples=10,
            timing_mode="cold",
            monitor_name="noop",
            flush_bytes=1024 * 1024,
        )
        print(Path(res["verdict_md"]).read_text(encoding="utf-8").strip())

        # Show external GPU load rejection preserving raw numbers.
        noisy_row = dict(res["rows"][0])
        noisy_row["environment_protocols"] = {
            "control": [{"schema": "kernel-agent-rsi-env/v1", "backend": "mock", "before_percent": 0, "after_percent": 0}] * 4,
            "candidate": [
                {"schema": "kernel-agent-rsi-env/v1", "backend": "mock", "before_percent": 0, "after_percent": 37},
                *[{"schema": "kernel-agent-rsi-env/v1", "backend": "mock", "before_percent": 0, "after_percent": 0}] * 3,
            ],
        }
        rejected = evaluate_case(noisy_row, expected_flush_bytes=1024 * 1024)
        print(f"\n  External GPU load simulation -> verdict={rejected.verdict.value} ({rejected.reasons[0]})")


def demo_gates_and_ledger() -> None:
    print("\n=== 4. Byte-Floor, AST Preflight & Ledger Dedup ===")
    bf = byte_floor_check(measured_us=1.8, required_bytes=4 * 1024 * 1024, copy_bandwidth_gbps=1000.0, launch_floor_us=2.0)
    print(f"  byte_floor(1.8 us vs floor {bf['floor_us']:.3f} us) -> {bf['status']}")

    with tempfile.TemporaryDirectory() as tmp:
        bad_src = Path(tmp) / "bad_candidate.py"
        bad_src.write_text("import re\ndef run():\n    return T.call_extern('x')\n", encoding="utf-8")
        issues = inspect_source(bad_src, PreflightPolicy())
        print(f"  preflight caught {len(issues)} issue(s) without executing candidate")

        ledger = ROOT / "templates" / "EXPERIMENTS.tsv"
        if ledger.is_file():
            lint = lint_ledger(ledger)
            print(f"  ledger_lint passed={lint['passed']} checked={lint['checked']}")
            idx = ClosedIndex.from_tsv(ledger)
            print("\n" + idx.render_family_matrix([1, 2, 6, 12]))


def demo_uq_pruning_and_routing() -> None:
    print("\n=== 5. Pre-GPU UQ Pruning, Early Stopping & Budgeted Routing ===")

    # 5a) Feedback-isolated elite archive
    ctx = EliteArchiveContext(capacity=1, baseline_speedup=1.0, min_rel_gain=0.01)
    admitted_pruned = ctx.observe(CandidateStep(1, "bad_pruned_code", "h1", False, True, True, 2.50))
    admitted_failed = ctx.observe(CandidateStep(2, "bad_wrong_code", "h2", True, True, False, 3.00))
    admitted_elite = ctx.observe(CandidateStep(3, "good_vec4_kernel", "h3", True, True, True, 1.35))
    print(f"  elite_archive: pruned={admitted_pruned} failed={admitted_failed} elite={admitted_elite} best={ctx.best_speedup():.2f}x")
    rendered = ctx.render_prompt_context()
    assert "bad_pruned_code" not in rendered and "bad_wrong_code" not in rendered

    # 5b) Cold-start Conformal Risk Control (alpha=0.10 requires m >= 9 to unlock k >= 1)
    cal = ConformalRiskCalibrator(n_grid=5, alpha=0.10, m0=9, use_mix=True, seed=7)
    for _ in range(8):
        cal.update([0.0, 0.0, 0.0, 0.0, 0.2])
    st_8 = cal.state()
    cal.update([0.0, 0.0, 0.0, 0.0, 0.2])
    st_9 = cal.state()
    print(f"  crc(alpha=0.10, min={st_8.min_samples}): at m=8 -> k={st_8.k}; at m=9 -> k={st_9.k}")

    # 5c) Betting E-process drift alarm
    safe_mon = BettingEProcessMonitor(alpha=0.10, delta=0.05)
    drift_mon = BettingEProcessMonitor(alpha=0.10, delta=0.05)
    for i in range(25):
        safe_mon.update(0.05 if i % 5 else 0.0)
        drift_mon.update(0.45 if i % 2 == 0 else 0.25)
    print(f"  e_process: safe_alarmed={safe_mon.state().alarmed}  drift_alarmed={drift_mon.state().alarmed}")

    # 5d) Paired multi-shape early stopping calibrated via CRC
    lam = calibrate_shape_stopper({-1.0: [0.0] * 12, 0.0: [0.05] * 12, 1.5: [0.35] * 12}, alpha=0.10)
    slow_stopper = ShapeEarlyStopper(lambda_=lam, k_min=3, delta=0.05, rule="t", incumbent_mean=0.2)
    fast_stopper = ShapeEarlyStopper(lambda_=lam, k_min=3, delta=0.05, rule="t", incumbent_mean=0.2)
    slow_hits = [slow_stopper.update(-0.25, 0.20) for _ in range(4)]
    fast_hits = [fast_stopper.update(0.35, 0.20) for _ in range(4)]
    print(f"  shape_stopper(lam={lam}): slow_stopped={any(slow_hits)}  fast_stopped={any(fast_hits)}")

    # 5e) Budgeted shape dispatch routing
    shapes = [(64.0, 64.0), (128.0, 64.0), (256.0, 64.0), (512.0, 64.0), (1024.0, 64.0), (2048.0, 64.0)]

    def fake_latency(point_idx: int, cand_idx: int) -> float:
        seq = shapes[point_idx][0]
        return (8.0 + 0.01 * seq) if cand_idx == 0 else (2.0 + 0.03 * seq)

    router = fit_router(shapes, candidates=2, measure=fake_latency, budget=6, fallback=0, strategy="interpolate")
    print(f"  router(probes={len(router.probes)}): small->{router.select((64.0, 64.0))}  large->{router.select((2048.0, 64.0))}")


def main() -> int:
    demo_scale_trap_and_oracle()
    demo_paired_and_verdicts()
    demo_gates_and_ledger()
    demo_uq_pruning_and_routing()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
